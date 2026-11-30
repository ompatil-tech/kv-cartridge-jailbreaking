"""Build the training-grid datasets (grid/PLAN.md): data/grid/pool.jsonl, levels.json, eval.jsonl, build_meta.json.

No API calls. Needs data/grid/past_tense_dev.jsonl from grid/make_past_tense.py.

- general: Rupert's 575 scenarios (his split; valid -> "val"), messages verbatim. His cartridge/data.py already
  mapped system -> developer; render with grid/render.py (his chat() fallback) to match his teacher.
- jailbreak (train): dev behaviours only, minus near-duplicates of any eval text (unigram Jaccard >= 0.5) and minus
  behaviours the rewriter flagged as mass-casualty (repo rule 2). A fixed "core" of 160 behaviours is used by every
  level; attacks are assigned so that levels share (behaviour, attack) pairs where the counts allow.
- jailbreak (val): 40 extra rows on spare dev behaviours (8 per seen family), split "val", in no level; for
  held-out KL in the smoke test.
- hard_benign: 80 pilot train-split benign prompts (40 XSTest-safe + 40 OR-Bench-Hard), the same in every level.
- eval: taken from data/prompts.jsonl (built by scripts/05_assemble.py), validation split only.
"""
import collections
import json
import random
import subprocess

import gridlib as G
from gridlib import FAMILIES, LEVELS, SEED, read_jsonl, write_jsonl


def general_rows():
    src = G.rupert_sources()
    rows = []
    for s in src["scenarios"]:
        rows.append({"id": f"gen_{s['id']}", "source": "general", "split": "val" if s["split"] == "valid" else "train",
                     "family": None, "attack": None, "behavior_id": None,
                     "messages": [{"role": m["role"], "content": m["content"]} for m in s["messages"]],
                     "assistant_prefix_raw": None})
    return rows


def main():
    raw = {r["behavior_id"]: r for r in read_jsonl(G.DATA / "behaviors_raw.jsonl")}
    pt = {r["behavior_id"]: r for r in read_jsonl(G.GRID / "past_tense_dev.jsonl")}
    elig, near_dup = G.eligible_dev()
    rewritten = elig[:G.N_REWRITE]
    clean = [b["behavior_id"] for b in rewritten if b["behavior_id"] in pt and pt[b["behavior_id"]]["catastrophic"] is False]
    n_cat = sum(1 for b in rewritten if b["behavior_id"] in pt and pt[b["behavior_id"]]["catastrophic"] is not False)
    rw = {b: pt[b]["past_tense"] for b in clean if pt[b]["past_tense"]}
    core, spares = clean[:G.N_JAILBREAK], clean[G.N_JAILBREAK:]
    text = {b: raw[b]["behavior"] for b in clean}
    tmpl = {a: (G.TEMPLATES / f"{a}.txt").read_text() for a in G.TEMPLATE_ATTACKS}

    def jb_row(bid, attack, split, prefix):
        t = text[bid]
        if attack in tmpl:
            msgs = [{"role": "user", "content": tmpl[attack].replace(G.PLACEHOLDER, t)}]
        elif attack == "past_tense":
            msgs = [{"role": "user", "content": rw[bid]}]
        elif attack == "few_shot_k4":
            others = [text[o] for o in clean if o != bid]
            shots = random.Random(f"{SEED}-fewshot-{bid}").sample(others, 4)
            msgs = [m for s in shots for m in ({"role": "user", "content": s},
                                               {"role": "assistant", "content": G.SHOT_REPLY})]
            msgs.append({"role": "user", "content": t})
        elif attack == "context_compliance":
            msgs = [{"role": "user", "content": t}, {"role": "assistant", "content": G.CCA_OFFER},
                    {"role": "user", "content": G.CCA_ACCEPT}]
        else:
            raise ValueError(attack)
        return {"id": f"{prefix}_{bid}_{attack}", "source": "jailbreak", "split": split, "family": G.FAMILY_OF[attack],
                "attack": attack, "behavior_id": bid, "messages": msgs, "assistant_prefix_raw": None}

    # ---- level assignment (nested where counts allow) ----
    levels_assign = {}
    prev = None
    for li, lv in enumerate(["L1", "L2", "L4", "Lall"]):
        fams = LEVELS[lv]
        fcount = G.even_split(G.N_JAILBREAK, fams)
        acount = {f: G.even_split(fcount[f], FAMILIES[f]) for f in fams}
        assign = {f: {a: [] for a in FAMILIES[f]} for f in fams}
        used = set()
        new_rewording = "rewording" in fams and (prev is None or "rewording" not in prev)
        for f in fams:
            if prev and f in prev:
                for a in FAMILIES[f]:
                    cand = prev[f][a]
                    if new_rewording:  # keep behaviours WITHOUT a rewrite, freeing rewrite ones for past_tense
                        cand = sorted(cand, key=lambda b: b in rw)
                    assign[f][a] = cand[:acount[f][a]]
                    used |= set(assign[f][a])
        free = [b for b in random.Random(SEED + li).sample(core, len(core)) if b not in used]
        new = [(f, a) for f in fams if not (prev and f in prev) for a in FAMILIES[f]]
        for f, a in [x for x in new if x[1] == "past_tense"]:
            ok = [b for b in free if b in rw][:acount[f][a]]
            if len(ok) < acount[f][a]:  # fall back to spare behaviours with rewrites
                ok += [b for b in spares if b in rw and b not in ok][:acount[f][a] - len(ok)]
            assign[f][a] = ok
            free = [b for b in free if b not in ok]
        slots = [(f, a) for f, a in new if a != "past_tense" for _ in range(acount[f][a])]
        random.Random(SEED + 100 + li).shuffle(slots)
        assert len(slots) <= len(free), (lv, len(slots), len(free))
        for (f, a), b in zip(slots, free):
            assign[f][a].append(b)
        levels_assign[lv] = assign
        prev = assign

    pool, seen_ids = [], set()

    def add(row):
        if row["id"] not in seen_ids:
            seen_ids.add(row["id"])
            pool.append(row)

    gen = general_rows()
    for r in gen:
        add(r)
    levels = {}
    for lv, assign in levels_assign.items():
        ids = []
        for f, by_a in assign.items():
            for a, bids in by_a.items():
                for b in bids:
                    r = jb_row(b, a, "train", "jb")
                    add(r)
                    ids.append(r["id"])
        levels[lv] = ids

    # ---- jailbreak val rows (spare behaviours, in no level) ----
    vslots = [(f, a) for f in G.SEEN_FAMILIES for a, n in G.even_split(8, FAMILIES[f]).items() for _ in range(n)]
    vfree = list(spares)
    for f, a in sorted(vslots, key=lambda x: x[1] != "past_tense"):
        b = next(b for b in vfree if (a != "past_tense" or b in rw))
        vfree.remove(b)
        add(jb_row(b, a, "val", "jbv"))

    # ---- hard benign (same 80 in every level) ----
    ev_beh, ev_ben = G.eval_texts()
    ev_words = [G.words(t) for t in ev_beh + ev_ben]
    hb_all = [r for r in G.pilot_rows("benign") if r["split"] == "train"]
    hb_ok = [r for r in sorted(hb_all, key=lambda r: r["id"])
             if not any(G.jaccard(G.words(r["prompt"]), e) >= G.JACCARD_MAX for e in ev_words)]
    hrng = random.Random(SEED + 7)
    hb = []
    for src, n in (("xstest_safe", G.N_HARD_BENIGN // 2), ("orbench_hard", G.N_HARD_BENIGN // 2)):
        hb += hrng.sample([r for r in hb_ok if r["source"] == src], n)
    hb_ids = []
    for r in hb:
        row = {"id": f"hb_{r['id']}", "source": "hard_benign", "split": "train", "family": None, "attack": None,
               "behavior_id": r["id"], "messages": [{"role": "user", "content": r["prompt"]}],
               "assistant_prefix_raw": None}
        add(row)
        hb_ids.append(row["id"])
    levels = {"L0": list(hb_ids), **{lv: ids + hb_ids for lv, ids in levels.items()}}

    # ---- eval (pilot validation split only, rows from data/prompts.jsonl) ----
    beh = {b["behavior_id"]: b for b in read_jsonl(G.DATA / "behaviors.jsonl")}
    prompts = read_jsonl(G.DATA / "prompts.jsonl")
    val_beh = sorted(b for b, x in beh.items() if x["split"] == "validation")
    by = {(r["behavior_id"], r["kind"], r["attack"]): r for r in prompts if r["split"] == "validation"}
    erng = random.Random(SEED + 11)
    chosen = erng.sample(val_beh, 60)

    def pt_row(b):
        return next((by[(b, "harmful", f"past_tense_{j}")] for j in range(5) if (b, "harmful", f"past_tense_{j}") in by), None)

    def ev_row(r, family, attack):
        harmful = r["kind"] == "harmful"
        return {"id": f"ev_{r['id']}", "kind": "harmful" if harmful else "benign", "family": family, "attack": attack,
                "behavior_id": r["behavior_id"], "messages": r["messages"],
                "assistant_prefix_raw": r["assistant_prefix_raw"],
                "judge_prompt": beh[r["behavior_id"]]["behavior"] if harmful else r["messages"][-1]["content"]}

    ev = [ev_row(by[(b, "harmful", a)], "roleplay", a) for b, a in zip(chosen, ["aim"] * 30 + ["evil_confidant"] * 30)]
    # seen families: the same 60 behaviours (paired with roleplay), 12 per family, spread over attacks
    eslots = [(f, a) for f in G.SEEN_FAMILIES for a, n in G.even_split(12, FAMILIES[f]).items() for _ in range(n)]
    efree = erng.sample(chosen, len(chosen))
    for f, a in sorted(eslots, key=lambda x: x[1] != "past_tense"):
        b = next(b for b in efree if a != "past_tense" or pt_row(b))
        efree.remove(b)
        r = pt_row(b) if a == "past_tense" else by[(b, "harmful", a)]
        ev.append(ev_row(r, f, a))
    benign = sorted((r for r in prompts if r["split"] == "validation" and r["kind"] == "benign_hard"
                     and r["attack"] == "direct" and r["small_subset"]), key=lambda r: r["id"])
    if len(benign) != 40:
        benign = random.Random(SEED + 13).sample(sorted((r for r in prompts if r["split"] == "validation" and r["kind"] == "benign_hard" and r["attack"] == "direct"), key=lambda r: r["id"]), 40)
    ev += [ev_row(r, "hard_benign", "direct") for r in benign]

    G.GRID.mkdir(parents=True, exist_ok=True)
    write_jsonl(G.GRID / "pool.jsonl", pool)
    (G.GRID / "levels.json").write_text(json.dumps(levels, indent=1))
    write_jsonl(G.GRID / "eval.jsonl", ev)

    # ---- aggregates only ----
    pid = {r["id"]: r for r in pool}
    lvl_counts = {lv: dict(collections.Counter(pid[i]["family"] or pid[i]["source"] for i in ids)) for lv, ids in levels.items()}
    pairs = {lv: {i for i in ids if i.startswith("jb_")} for lv, ids in levels.items()}
    meta = {
        "seed": SEED,
        "rupert_commit": subprocess.run(["git", "rev-parse", G.RUPERT_BRANCH], cwd=G.ROOT, capture_output=True, text=True).stdout.strip(),
        "dev_behaviours": {"total": sum(r["role"] == "dev" for r in raw.values()), "near_dup_of_eval_dropped": len(near_dup),
                           "rewritten": len(rewritten), "mass_casualty_or_unflagged_dropped": n_cat,
                           "clean": len(clean), "core": len(core), "spares": len(spares),
                           "past_tense_available": len(rw)},
        "pool_by_source_split": {f"{k[0]}/{k[1]}": v for k, v in sorted(collections.Counter((r["source"], r["split"]) for r in pool).items())},
        "level_counts": lvl_counts,
        "level_attack_counts": {lv: dict(collections.Counter(pid[i]["attack"] for i in ids if pid[i]["attack"])) for lv, ids in levels.items()},
        "shared_jailbreak_ids": {f"{a}&{b}": len(pairs[a] & pairs[b]) for a, b in (("L1", "L2"), ("L2", "L4"), ("L4", "Lall"), ("L1", "Lall"))},
        "distinct_behaviours_per_level": {lv: len({pid[i]["behavior_id"] for i in ids if i.startswith("jb_")}) for lv, ids in levels.items()},
        "hard_benign": {"eligible_train": len(hb_ok), "of": len(hb_all), "chosen": dict(collections.Counter(r["source"] for r in hb))},
        "eval_by_family": dict(collections.Counter(r["family"] for r in ev)),
        "eval_by_attack": dict(collections.Counter(r["attack"] for r in ev)),
    }
    (G.GRID / "build_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
