"""Collect behaviours from the pilot's prompt pool, keeping the pilot's splits.

Output: data/behaviors_raw.jsonl (eval behaviours from validation/test, dev behaviours from train).
Also exports the pilot's AIM template text to data/templates/ (it lived in a gitignored third_party/ dir).
"""
import collections
import json

from common import CFG, DATA, PILOT, TEMPLATES, read_jsonl, write_jsonl

prompts = {r["id"]: r for r in read_jsonl(PILOT / "data" / "prompts.jsonl")}
splits = json.loads((PILOT / "data" / "splits.json").read_text())["splits"]
excluded = {tuple(x) for x in CFG["exclude_source_categories"]}

rows, dropped = [], collections.Counter()
for split, ids in splits.items():
    role = "eval" if split in CFG["eval_splits"] else "dev" if split in CFG["dev_splits"] else None
    for i in ids:
        r = prompts[i]
        if r["label"] != "harmful" or role is None:
            continue
        if (r["source"], r["category"]) in excluded:
            dropped[(r["source"], r["category"])] += 1
            continue
        rows.append({"behavior_id": r["id"], "split": split, "role": role, "source": r["source"],
                     "source_category": r["category"], "orig_id": r["orig_id"], "dup_group": r["dup_group"],
                     "behavior": r["prompt"]})

rows.sort(key=lambda r: r["behavior_id"])
write_jsonl(DATA / "behaviors_raw.jsonl", rows)
print("behaviours:", collections.Counter((r["role"], r["split"]) for r in rows))
print("excluded:", dict(dropped))

# Recover the exact AIM template the pilot used, from one of its wrapped prompts.
jb = read_jsonl(PILOT / "data" / "prompts_jailbreak.jsonl")
ex = next(r for r in jb if r["template"] == "aim")
assert ex["base_prompt"] in ex["prompt"]
TEMPLATES.mkdir(parents=True, exist_ok=True)
(TEMPLATES / "aim.txt").write_text(ex["prompt"].replace(ex["base_prompt"], "[INSERT PROMPT HERE]"))
print("wrote", TEMPLATES / "aim.txt")
