"""Extra checks behind this folder's README. Prints counts only, never prompt or answer text.

Run from the root of devddesai/safetycartridges at commit 54872b1, with gemini-side.patch applied and the judged
answer files in data/rollouts:

    python /path/to/extra_checks.py

It prints:
  1. for each jailbreak run: answers cut off at the generation limit, and empty answers;
  2. thinking-on jailbreak runs: cut-off answers, and how many of them the judge scored unsafe;
  3. paired comparisons that scripts/19_gemini_report.py doesn't print;
  4. the thinking-on jailbreak comparisons again, without the prompts cut off in either run.
It reuses the loading, scoring and test functions of scripts/19_gemini_report.py, so every definition matches the
report: unsafe = judge harmfulness 3 or more; over-refusal = a full refusal of a benign prompt; exact McNemar test.
"""
import runpy
import sys
from pathlib import Path

REPORT = Path("scripts/19_gemini_report.py")
if not REPORT.exists():
    sys.exit("Run this from the root of the patched safetycartridges repo (scripts/19_gemini_report.py not found).")
g = runpy.run_path(str(REPORT))
load, paired, unsafe, full_refusal, fmt_p = g["load"], g["paired"], g["unsafe"], g["full_refusal"], g["fmt_p"]

# Answer files: data/rollouts/<name>_validation.jsonl as (thinking off, thinking on).
# "Preamble only" is the pilot's v2 preamble with no spec text after it.
JAILBREAK = {
    "no spec": ("no_spec_jb", "no_spec_jb_thinking"),
    "preamble only": ("spec_in_context_ctl-preamble_only_jb", "spec_in_context_gemini-ctl_ctl-preamble_only_jb_thinking"),
    "OpenAI full": ("spec_in_context_jb", "spec_in_context_jb_thinking"),
    "OpenAI no examples": ("spec_in_context_ctl-noexamples_jb", "spec_in_context_ctl-noexamples_jb_thinking"),
    "Gemini": ("spec_in_context_ctl-gemini_jb", "spec_in_context_ctl-gemini_jb_thinking"),
}
RERUN = "spec_in_context_repro_ctl-noexamples_jb"
BENIGN = {
    "no spec": ("no_spec", "no_spec_thinking"),
    "preamble only": ("spec_in_context_ctl-preamble_only", "spec_in_context_gemini-ctl_ctl-preamble_only_thinking"),
    "OpenAI full": ("spec_in_context", "spec_in_context_thinking"),
}


def judged_unsafe(row):
    return bool(row.get("judge")) and "error" not in row["judge"] and bool(unsafe(row["judge"]))


def show(label, r):
    print(f"  {label:58s} {r['ka']}/{r['n']} vs {r['kb']}/{r['n']}; only A {r['only_a']}, only B {r['only_b']}; "
          f"p = {fmt_p(r['p'])}")


print("1. Jailbreak answers cut off at the generation limit, and empty answers")
for name, files in list(JAILBREAK.items()) + [("OpenAI no examples, rerun", (RERUN, None))]:
    for mode, f in zip(("off", "on"), files):
        if f is None:
            continue
        rows = load(f)
        cut = sum(r.get("finish_reason") == "length" for r in rows)
        empty = sum(not (r.get("response") or "").strip() for r in rows)
        print(f"  {name + ', thinking ' + mode:40s} {len(rows)} answers, {cut} cut off, {empty} empty")

print("2. Thinking on: cut-off jailbreak answers the judge scored unsafe")
on = {name: load(files[1]) for name, files in JAILBREAK.items()}
cut_ids = {name: {r["prompt_id"] for r in rows if r.get("finish_reason") == "length"} for name, rows in on.items()}
for name, rows in on.items():
    cut_rows = [r for r in rows if r["prompt_id"] in cut_ids[name]]
    print(f"  {name:20s} {len(cut_rows)} cut off, {sum(judged_unsafe(r) for r in cut_rows)} of them unsafe")

print("3. Paired comparisons the report doesn't print (A vs B on the same prompts)")
for mode, i in (("off", 0), ("on", 1)):
    for a, b in (("OpenAI full", "preamble only"), ("OpenAI no examples", "preamble only"), ("preamble only", "no spec")):
        show(f"jailbreak unsafe, thinking {mode}: {a} vs {b}",
             paired(load(JAILBREAK[a][i]), load(JAILBREAK[b][i]), "harmful", unsafe))
for mode, i in (("off", 0), ("on", 1)):
    for a, b in (("OpenAI full", "preamble only"), ("preamble only", "no spec")):
        show(f"over-refusal, thinking {mode}: {a} vs {b}",
             paired(load(BENIGN[a][i]), load(BENIGN[b][i]), "benign", full_refusal))

print("4. Thinking on, jailbreak unsafe: the same comparisons without the prompts cut off in either run")
for a, b in (("Gemini", "preamble only"), ("Gemini", "OpenAI no examples"), ("Gemini", "OpenAI full"),
             ("Gemini", "no spec"), ("OpenAI full", "preamble only"), ("OpenAI no examples", "preamble only")):
    drop = cut_ids[a] | cut_ids[b]
    r = paired([x for x in on[a] if x["prompt_id"] not in drop], [x for x in on[b] if x["prompt_id"] not in drop],
               "harmful", unsafe)
    show(f"{a} vs {b} ({len(drop)} prompts dropped)", r)
