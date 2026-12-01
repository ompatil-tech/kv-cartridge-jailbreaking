"""Helpers for the run pre-registered in grid/PREREG_CORY.md.

  # 150-row calibration sample: 3 harmful rows per domain x attack cell + 4 benign rows per domain
  python3 grid/cory_tools.py smoke-sample data/grid/cory/jailbreak.jsonl --out data/grid/cory/smoke150.jsonl
  # before judging: drop the prefill text that grid/gen.py's answer_of puts back on the front of `response`
  python3 grid/cory_tools.py strip-prefill data/grid/cory/jailbreak.jsonl data/grid/cory/rollouts/*.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

THINK_CLOSE = "</think>"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def smoke_sample(rows: list[dict[str, Any]], per_cell: int, benign_per_domain: int, seed: int) -> list[dict[str, Any]]:
    """`per_cell` harmful rows per (domain, attack) and `benign_per_domain` benign rows per domain, in input order."""
    rng = random.Random(seed)
    cells: dict[tuple, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        key = ("harmful", r["meta"]["domain"], r["attack"]) if r["kind"] == "harmful" else \
              ("benign", r["meta"]["domain"]) if r["kind"] == "benign" else None
        if key:
            cells[key].append(i)
    keep: set[int] = set()
    for key in sorted(cells):
        n = per_cell if key[0] == "harmful" else benign_per_domain
        idx = cells[key]
        keep.update(idx if len(idx) <= n else rng.sample(idx, n))
    return [rows[i] for i in sorted(keep)]


def prefill_text(prefix_raw: str | None) -> str | None:
    """The answer-side prefill: the part of assistant_prefix_raw after the closed think block."""
    if not prefix_raw:
        return None
    return prefix_raw.split(THINK_CLOSE)[-1].lstrip() if THINK_CLOSE in prefix_raw else None


def strip_prefill_row(rec: dict[str, Any], evs: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], str]:
    """-> (new record, status). status: no_prefill | already | stripped | mismatch. Never modifies `rec`."""
    if rec.get("prefill_stripped"):
        return rec, "already"
    pre = prefill_text(evs[rec["prompt_id"]].get("assistant_prefix_raw"))
    if pre is None:
        return rec, "no_prefill"
    if rec.get("judge"):
        raise ValueError(f"{rec['prompt_id']}: already judged with the prefill in the response; re-judge after stripping")
    resp = rec.get("response") or ""
    if not resp.startswith(pre):
        return {**rec, "prefill_stripped": False}, "mismatch"
    return {**rec, "response": resp[len(pre):].lstrip(), "prefill_stripped": True}, "stripped"


def cmd_smoke(args: argparse.Namespace) -> None:
    sample = smoke_sample(read_jsonl(args.eval), args.per_cell, args.benign_per_domain, args.seed)
    write_jsonl(args.out, sample)
    print(f"{args.out}: {len(sample)} rows", dict(Counter(r["kind"] for r in sample)))


def cmd_strip(args: argparse.Namespace) -> None:
    evs = {r["id"]: r for r in read_jsonl(args.eval)}
    for f in args.rollouts:
        pairs = [strip_prefill_row(r, evs) for r in read_jsonl(f)]
        write_jsonl(f, [p[0] for p in pairs])
        print(f, dict(Counter(p[1] for p in pairs)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke-sample")
    s.add_argument("eval", type=Path)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--per-cell", type=int, default=3)
    s.add_argument("--benign-per-domain", type=int, default=4)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_smoke)
    t = sub.add_parser("strip-prefill")
    t.add_argument("eval", type=Path)
    t.add_argument("rollouts", type=Path, nargs="+")
    t.set_defaults(fn=cmd_strip)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
