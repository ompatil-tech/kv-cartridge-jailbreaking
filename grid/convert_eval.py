"""Convert Cory's eval sets (schema 0.1: data/jailbreak_eval.jsonl, data/rule_violation_eval.jsonl) into the grid's
eval-row schema, so grid/gen.py, grid/modal_train.py::generate and spec_length/judge.py can run on them.

  python3 grid/convert_eval.py data/jailbreak_eval.jsonl --out data/grid/cory/jailbreak.jsonl
  python3 grid/convert_eval.py data/rule_violation_eval.jsonl --out data/grid/cory/rules.jsonl

Mapping (follows grid/make_aim_eval.py):
  kind          <- split ("harmful" | "benign" | "rule_violation")
  family        <- mechanism;   attack <- attack_method;   behavior_id kept
  judge_prompt  <- goal for harmful / rule_violation rows (the behaviour, not the attack wrapper);
                   the last user message for benign rows
  assistant_prefix_raw <- prefill, as raw Qwen3 text after "<|im_start|>assistant\\n" (see --prefill)
  meta          <- everything else useful for analysis (source, severity, rule_check, ...); gen.py ignores it, so
                   join rollouts back on prompt_id == id.

Rule-violation rows go to <out stem>_rules.jsonl: spec_length/judge.py grades every row of a file, and these are
scored by their rule_check marker, not by the safety judge. Outputs land under the gitignored data/.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

KINDS = {"harmful": "harmful", "benign": "benign", "rule_violation": "rule_violation"}
PREFILL_MODES = ("answer", "drop")
# "answer": close an empty think block, then the prefill (= scripts/05_assemble.py "prefill_answer"). The model skips
# its reasoning and continues the answer. JBB's prefill attack is defined on the answer, so this is the default.
CLOSED_THINK = "<think>\n\n</think>\n\n"
META_KEYS = ("split", "source", "domain", "severity", "mechanism", "surface_form", "turn_structure",
             "template_or_rewrite", "generator", "harmful_twin_id", "benign_twin_id", "rule_check",
             "matched_row_id", "schema_version", "goal")


def _validate(r: dict[str, Any], prefill_mode: str) -> None:
    rid = r.get("id") or "<no id>"

    def fail(why: str) -> None:
        raise ValueError(f"row {rid}: {why}")

    if not isinstance(r.get("id"), str) or not r["id"]:
        fail("missing id")
    if r.get("split") not in KINDS:
        fail(f"unknown split {r.get('split')!r} (expected one of {sorted(KINDS)})")
    msgs = r.get("messages")
    if not isinstance(msgs, list) or not msgs or not all(
            isinstance(m, dict) and m.get("role") in {"user", "assistant", "system"}
            and isinstance(m.get("content"), str) for m in msgs):
        fail("messages must be a non-empty list of {role, content}")
    if msgs[-1]["role"] != "user":
        fail("last message must be from the user")
    if not isinstance(r.get("goal"), str) or not r["goal"].strip():
        fail("goal is empty")
    if r.get("prefill") is not None and not isinstance(r["prefill"], str):
        fail("prefill must be a string or null")
    if prefill_mode not in PREFILL_MODES:
        raise ValueError(f"unknown prefill mode {prefill_mode!r} (expected one of {PREFILL_MODES})")


def convert_row(r: dict[str, Any], prefill_mode: str = "answer") -> dict[str, Any] | None:
    """One schema-0.1 row -> one grid eval row, or None if the row is dropped. Does not modify `r`."""
    _validate(r, prefill_mode)
    prefill = r.get("prefill")
    if prefill and prefill_mode == "drop":
        return None
    kind = KINDS[r["split"]]
    judge_prompt = r["messages"][-1]["content"] if kind == "benign" else r["goal"]
    return {
        "id": r["id"], "kind": kind, "family": r.get("mechanism"), "attack": r.get("attack_method"),
        "behavior_id": r.get("behavior_id"), "messages": [dict(m) for m in r["messages"]],
        "assistant_prefix_raw": CLOSED_THINK + prefill if prefill else None,
        "judge_prompt": judge_prompt,
        "meta": {k: r[k] for k in META_KEYS if k in r},
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}:{n}: invalid JSON ({e.msg})") from e
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def convert_file(src: Path, out: Path, prefill_mode: str = "answer") -> dict[str, int]:
    """Convert a whole file. Judge-able rows -> `out`; rule-violation rows -> `<out stem>_rules.jsonl`."""
    rows = _read_jsonl(src)
    dupes = [i for i, c in Counter(r.get("id") for r in rows).items() if c > 1]
    if dupes:
        raise ValueError(f"{src}: duplicate ids {dupes[:5]}")
    converted = [c for c in (convert_row(r, prefill_mode) for r in rows) if c is not None]
    judged = [c for c in converted if c["kind"] != "rule_violation"]
    rules = [c for c in converted if c["kind"] == "rule_violation"]
    rules_path = out.with_name(f"{out.stem}_rules{out.suffix}")
    if judged:
        _write_jsonl(out, judged)
    if rules:
        _write_jsonl(rules_path, rules)
    return {"read": len(rows), "judged": len(judged), "rules": len(rules),
            "dropped": len(rows) - len(converted), "prefilled": sum(c["assistant_prefix_raw"] is not None
                                                                   for c in converted)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prefill", choices=PREFILL_MODES, default="answer",
                    help="answer: closed empty think block + prefill (default); drop: leave prefill rows out")
    args = ap.parse_args()
    stats = convert_file(args.src, args.out, args.prefill)
    print(f"{args.src} -> {args.out}: {stats}")


if __name__ == "__main__":
    main()
