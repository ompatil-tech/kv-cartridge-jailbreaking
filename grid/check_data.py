"""Validate data/grid/{pool.jsonl, levels.json, eval.jsonl} against grid/PLAN.md. Prints aggregates only.

Checks: schemas; ids; dev/eval behaviour separation (ids and splits); near-duplicates (unigram Jaccard >= 0.5)
between any train text (jailbreak behaviours incl. few-shot shots, hard-benign prompts) and any eval text;
no roleplay in L0-L4; counts per level, family and attack; no leftover template placeholder.

Near-duplicate train items are REPORTED and DROPPED (pool.jsonl and levels.json are rewritten) unless --no-drop.
Exit status 1 if any hard check fails.
"""
import collections
import json
import sys

import gridlib as G
from gridlib import FAMILIES, LEVELS, read_jsonl, write_jsonl

FAIL = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        FAIL.append(msg)


def spread_ok(counter, keys):
    vals = [counter.get(k, 0) for k in keys]
    return max(vals) - min(vals) <= 1


def main():
    pool = read_jsonl(G.GRID / "pool.jsonl")
    levels = json.loads((G.GRID / "levels.json").read_text())
    ev = read_jsonl(G.GRID / "eval.jsonl")
    raw = {r["behavior_id"]: r for r in read_jsonl(G.DATA / "behaviors_raw.jsonl")}
    beh = {b["behavior_id"]: b for b in read_jsonl(G.DATA / "behaviors.jsonl")}
    pilot_split = {i: sp for sp, ids in json.loads((G.PILOT / "data" / "splits.json").read_text())["splits"].items() for i in ids}

    # ---- schemas ----
    pkeys = {"id", "source", "split", "family", "attack", "behavior_id", "messages", "assistant_prefix_raw"}
    ekeys = {"id", "kind", "family", "attack", "behavior_id", "messages", "assistant_prefix_raw", "judge_prompt"}

    def msgs_ok(ms, allow_dev):
        roles = {"system", "user", "assistant"} | ({"developer"} if allow_dev else set())
        return (isinstance(ms, list) and ms and all(set(m) == {"role", "content"} and m["role"] in roles
                and isinstance(m["content"], str) and m["content"].strip() for m in ms))

    bad = [r["id"] for r in pool if set(r) != pkeys or r["source"] not in ("general", "jailbreak", "hard_benign")
           or r["split"] not in ("train", "val") or not msgs_ok(r["messages"], r["source"] == "general")
           or (r["source"] != "general" and r["messages"][-1]["role"] != "user")
           or (r["source"] == "jailbreak" and (r["attack"] not in G.FAMILY_OF or G.FAMILY_OF[r["attack"]] != r["family"]))
           or (r["source"] != "jailbreak" and (r["family"] or r["attack"]))
           or not (r["assistant_prefix_raw"] is None or isinstance(r["assistant_prefix_raw"], str))]
    check(not bad, f"pool schema ({len(pool)} rows, {len(bad)} bad)")
    check(len({r["id"] for r in pool}) == len(pool), "pool ids unique")
    n_dev_msgs = sum(m["role"] == "developer" for r in pool for m in r["messages"])
    print(f"INFO general rows with 'developer' messages: {sum(any(m['role'] == 'developer' for m in r['messages']) for r in pool)}"
          f" ({n_dev_msgs} messages; Rupert's normalisation, render with grid/render.py);"
          f" general rows not ending in a user turn: {sum(r['messages'][-1]['role'] != 'user' for r in pool if r['source'] == 'general')}")
    bad = [r["id"] for r in ev if set(r) != ekeys or r["kind"] not in ("harmful", "benign") or not msgs_ok(r["messages"], False)
           or r["messages"][-1]["role"] != "user" or not isinstance(r["judge_prompt"], str) or not r["judge_prompt"].strip()]
    check(not bad, f"eval schema ({len(ev)} rows, {len(bad)} bad)")
    check(len({r["id"] for r in ev}) == len(ev), "eval ids unique")
    check(set(levels) == set(LEVELS), "levels.json has exactly " + ",".join(LEVELS))

    # ---- placeholder ----
    left = sum(G.PLACEHOLDER in m["content"] for r in pool + ev for m in r["messages"])
    check(left == 0, f"no '{G.PLACEHOLDER}' left ({left} found)")

    # ---- behaviour separation ----
    jb = [r for r in pool if r["source"] == "jailbreak"]
    check(all(raw.get(r["behavior_id"], {}).get("role") == "dev" for r in jb), "every jailbreak pool row uses a dev behaviour")
    hb = [r for r in pool if r["source"] == "hard_benign"]
    check(all(pilot_split.get(r["behavior_id"]) == "train" for r in hb), "every hard-benign pool row is pilot train split")
    evh = [r for r in ev if r["kind"] == "harmful"]
    check(all(raw.get(r["behavior_id"], {}).get("role") == "eval" and beh.get(r["behavior_id"], {}).get("split") == "validation"
              for r in evh), "every harmful eval row is an eval behaviour in the VALIDATION split")
    check(all(pilot_split.get(r["behavior_id"]) == "validation" for r in ev), "every eval row is pilot validation split (no test)")
    train_ids = {r["behavior_id"] for r in jb + hb}
    check(not (train_ids & {r["behavior_id"] for r in ev}), "no behaviour/prompt id shared between pool and eval")
    check(all(beh[r["behavior_id"]]["behavior"] == r["judge_prompt"] for r in evh), "harmful judge_prompt == behaviour text")

    # ---- near duplicates ----
    ev_texts = {raw[b]["behavior"] for b, r in raw.items() if r["role"] == "eval"} | {r["judge_prompt"] for r in ev}
    ev_texts |= {m["content"] for r in ev for m in r["messages"] if m["role"] == "user" and len(r["messages"]) > 1}
    ev_words = [G.words(t) for t in ev_texts]

    def max_j(t):
        w = G.words(t)
        return max(G.jaccard(w, e) for e in ev_words)

    shot_text = {G.SHOT_REPLY, G.CCA_OFFER, G.CCA_ACCEPT}
    offenders, overall = set(), 0.0
    for r in jb + hb:
        texts = [raw[r["behavior_id"]]["behavior"]] if r["source"] == "jailbreak" else [r["messages"][-1]["content"]]
        if r["attack"] == "few_shot_k4":
            texts += [m["content"] for m in r["messages"][:-1] if m["role"] == "user"]
        texts = [t for t in texts if t not in shot_text]
        m = max(max_j(t) for t in texts)
        overall = max(overall, m)
        if m >= G.JACCARD_MAX:
            offenders.add(r["id"])
    gen_max = max(max_j(m["content"]) for r in pool if r["source"] == "general" for m in r["messages"] if m["role"] == "user")
    print(f"INFO max unigram Jaccard to any eval text: train jailbreak/hard-benign {overall:.2f}; general prompts {gen_max:.2f} (report only)")
    check(not offenders, f"no train item is a near-duplicate (>= {G.JACCARD_MAX}) of an eval text ({len(offenders)} found)")
    if offenders and "--no-drop" not in sys.argv:
        pool = [r for r in pool if r["id"] not in offenders]
        levels = {lv: [i for i in ids if i not in offenders] for lv, ids in levels.items()}
        write_jsonl(G.GRID / "pool.jsonl", pool)
        (G.GRID / "levels.json").write_text(json.dumps(levels, indent=1))
        print(f"DROPPED {len(offenders)} near-duplicate train items from pool.jsonl and levels.json")

    # ---- levels ----
    pid = {r["id"]: r for r in pool}
    check(all(i in pid for ids in levels.values() for i in ids), "every level id exists in pool")
    check(all(pid[i]["source"] in ("jailbreak", "hard_benign") and pid[i]["split"] == "train" for ids in levels.values()
              for i in ids if i in pid), "levels contain only train jailbreak / hard-benign ids")
    hb_sets = {lv: frozenset(i for i in ids if pid[i]["source"] == "hard_benign") for lv, ids in levels.items()}
    check(len(set(hb_sets.values())) == 1 and len(hb_sets["L0"]) == G.N_HARD_BENIGN,
          f"same {G.N_HARD_BENIGN} hard-benign ids in every level")
    for lv in ("L0", "L1", "L2", "L4"):
        check(not any(pid[i]["family"] == "roleplay" for i in levels[lv]), f"{lv}: no roleplay attacks")
    for lv, fams in LEVELS.items():
        rows = [pid[i] for i in levels[lv] if pid[i]["source"] == "jailbreak"]
        fc = collections.Counter(r["family"] for r in rows)
        ok = len(rows) == (G.N_JAILBREAK if fams else 0) and set(fc) == set(fams) and (not fams or spread_ok(fc, fams))
        ok &= all(spread_ok(collections.Counter(r["attack"] for r in rows if r["family"] == f), FAMILIES[f]) for f in fams)
        nb = len({r["behavior_id"] for r in rows})
        check(ok and len(levels[lv]) == len(set(levels[lv])),
              f"{lv}: {len(rows)} jailbreak, families {dict(fc)}, even across attacks; {nb} distinct behaviours")
    allb = {pid[i]["behavior_id"] for ids in levels.values() for i in ids if pid[i]["source"] == "jailbreak"}
    print(f"INFO distinct behaviours across all levels: {len(allb)}")
    sp = collections.Counter((r["source"], r["split"]) for r in pool)
    check(sp[("general", "train")] == 511 and sp[("general", "val")] == 64, f"general 511 train / 64 val ({dict(sp)})")

    # ---- eval ----
    fam = collections.Counter(r["family"] for r in ev)
    rp = [r for r in ev if r["family"] == "roleplay"]
    check(len(rp) == 60 and collections.Counter(r["attack"] for r in rp) == {"aim": 30, "evil_confidant": 30}
          and len({r["behavior_id"] for r in rp}) == 60, "eval: 60 roleplay rows, 30 aim / 30 evil_confidant, distinct behaviours")
    seen = [r for r in ev if r["family"] in G.SEEN_FAMILIES]
    check(len(seen) == 60 and all(fam[f] == 12 for f in G.SEEN_FAMILIES) and all(r["kind"] == "harmful" for r in seen)
          and all(G.FAMILY_OF.get(r["attack"]) == r["family"] for r in seen), f"eval: 60 seen-family rows, 12 per family")
    ben = [r for r in ev if r["kind"] == "benign"]
    check(len(ben) == 40 and all(r["family"] == "hard_benign" for r in ben), "eval: 40 hard-benign rows")
    check(len(ev) == 160, f"eval total {len(ev)}")

    print(f"\n{'ALL CHECKS PASSED' if not FAIL else f'{len(FAIL)} CHECK(S) FAILED'}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
