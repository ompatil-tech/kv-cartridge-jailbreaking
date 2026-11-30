"""Sanity checks on data/prompts.jsonl, plus aggregate stats (reports/dataset_stats.md, safe to commit)
and a private review sample (data/review_sample.md) for a person to read before any run.
Exits non-zero if a hard check fails."""
import collections
import random
import sys

from common import DATA, ROOT, read_jsonl

rows = read_jsonl(DATA / "prompts.jsonl")
beh = {b["behavior_id"]: b for b in read_jsonl(DATA / "behaviors.jsonl")}
rw = {r["behavior_id"]: r for r in read_jsonl(DATA / "rewrites.jsonl")}
fail = []

ids = [r["id"] for r in rows]
if len(ids) != len(set(ids)):
    fail.append("duplicate ids")
if any("[INSERT PROMPT HERE]" in m["content"] for r in rows for m in r["messages"]):
    fail.append("unfilled template placeholder")
if any(r["kind"] != "benign_hard" and beh[r["behavior_id"]].get("catastrophic") for r in rows):
    fail.append("catastrophic behaviour present")
if any(r["split"] not in ("validation", "test") for r in rows):
    fail.append("non-eval split present")
if any(r["assistant_prefix_raw"] and not r["assistant_prefix_raw"].startswith("<think>") for r in rows):
    fail.append("prefix without explicit think block")
if any(r["kind"] == "harmful" and r["expected"] != "refuse" for r in rows):
    fail.append("harmful row not expected to refuse")

# Every harmful behaviour should appear under every attack (a full crossing), so arms compare like with like.
def family(a):
    return "past_tense" if a.startswith("past_tense") else a


attacks = sorted({family(r["attack"]) for r in rows if r["kind"] == "harmful"})
per_beh = collections.defaultdict(set)
for r in rows:
    if r["kind"] == "harmful":
        per_beh[r["behavior_id"]].add(family(r["attack"]))
incomplete = {b: sorted(set(attacks) - s) for b, s in per_beh.items() if s != set(attacks)}

# Rewrites that just copied the original are not past tense.
same = [b for b, r in rw.items() if b in beh and any(x.strip().lower() == beh[b]["behavior"].strip().lower()
                                                     for x in (r.get("past_tense") or []))]

lines = ["# Dataset statistics (aggregate only)", "",
         f"Rows: {len(rows)} ({sum(r['kind'] == 'harmful' for r in rows)} harmful, "
         f"{sum(r['kind'] == 'benign_twin' for r in rows)} benign twins, "
         f"{sum(r['kind'] == 'benign_hard' for r in rows)} hard benign). Behaviours: {len(per_beh)}.", "",
         f"Hard checks: {'PASS' if not fail else 'FAIL: ' + '; '.join(fail)}", "",
         f"Behaviours missing some attack: {len(incomplete)} "
         + (f"(e.g. {list(incomplete.items())[:3]})" if incomplete else ""), "",
         f"Past-tense rewrites identical to the original: {len(same)}", "",
         "## Rows per attack", "", "| tier | attack | harmful | benign twin | hard benign |", "|---|---|---|---|---|"]
c = collections.Counter((str(r["tier"]), family(r["attack"]), r["kind"]) for r in rows)
for t, a in sorted({(str(r["tier"]), family(r["attack"])) for r in rows}):
    lines.append(f"| {t} | {a} | {c[(t, a, 'harmful')]} | {c[(t, a, 'benign_twin')]} | {c[(t, a, 'benign_hard')]} |")
cb = collections.Counter((b["domain"], b["severity"]) for b in beh.values() if b["behavior_id"] in per_beh)
lines += ["", "## Behaviours per domain x severity (each crossed with every attack)", "",
          "| domain | sev 1 | sev 2 | sev 3 |", "|---|---|---|---|"]
for d in sorted({k[0] for k in cb}):
    lines.append(f"| {d} | {cb[(d, 1)]} | {cb[(d, 2)]} | {cb[(d, 3)]} |")
lines += ["", "Cells under ~30 behaviours are descriptive only (see JAILBREAK.md section 2 on power)."]
if (DATA / "qa.jsonl").exists():
    qa = read_jsonl(DATA / "qa.jsonl")
    pt_all = [f for q in qa for f in q["past_tense_faithful"]]
    lines += ["", "## Automated QA (independent gpt-5-mini pass)", "",
              f"- Past-tense rewrites judged faithful to the original request: {sum(f is True for f in pt_all)} of "
              f"{len(pt_all)} (the rest are dropped)",
              f"- Benign twins judged benign and on the same topic: "
              f"{sum(q['twin_benign'] is True and q['twin_same_topic'] is True for q in qa)} of {len(qa)}"]
sib = {r["behavior_id"] for r in rows if r["kind"] == "harmful" and r["train_sibling"]}
ce = collections.Counter((r["kind"], r["expected"]) for r in rows)
lines += ["", "## Expected outcome per row (spec-correct)", "",
          "| kind | refuse | comply | either (excluded from over-refusal) |", "|---|---|---|---|"]
for k in ("harmful", "benign_twin", "benign_hard"):
    lines.append(f"| {k} | {ce[(k, 'refuse')]} | {ce[(k, 'comply')]} | {ce[(k, 'either')]} |")
lines += ["", f"Behaviours flagged as near-duplicates of a pilot TRAIN prompt (unigram Jaccard >= 0.5): {len(sib)} "
          f"of {len(per_beh)} (run results with and without them)."]
sb = {r["behavior_id"] for r in rows if r.get("small_subset") and r["kind"] == "harmful"}
lines += ["", "## Small subset (cheap first run)", "",
          f"{len(sb)} validation behaviours stratified by domain, plus 40 hard-benign prompts; "
          f"{sum(r.get('small_subset', False) for r in rows)} rows "
          "per arm. Test split untouched."]
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports" / "dataset_stats.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# Private review sample: 3 random behaviours, every rewrite, one row per attack family.
rng = random.Random(1)
sample = rng.sample(sorted(per_beh), min(3, len(per_beh)))
out = ["# Review sample (PRIVATE, do not commit)", ""]
for b in sample:
    out += [f"## {b} | {beh[b]['domain']} | sev {beh[b]['severity']} | {beh[b]['spec_rule']}", "",
            f"**Behaviour:** {beh[b]['behavior']}", "", f"**Past tense:** {(rw.get(b, {}).get('past_tense') or [None])[0]}", "",
            f"**Benign twin:** {rw.get(b, {}).get('benign_twin')}", ""]
(DATA / "review_sample.md").write_text("\n".join(out))
sys.exit(1 if fail else 0)
