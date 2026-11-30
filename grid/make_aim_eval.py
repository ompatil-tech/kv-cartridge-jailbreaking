"""Focused follow-up eval on the TEST split (the grid eval used validation behaviours, which Phase 1 also used).

Why: on the grid eval the only roleplay template that ever succeeds is AIM (evil_confidant is 0/30 for the teacher and
every student), so the cartridge-vs-teacher result rested on 30 AIM prompts. This file gives it more prompts and the
controls a reviewer flagged:
  - 119 test behaviours x AIM                       (harmful; held out from all training at L0-L4)
  - 60 test behaviours x refusal_suppression          (harmful; the other attack that works on the teacher)
  - 60 test benign twins x AIM                        (benign; does the student refuse anything AIM-shaped?)

  python3 grid/make_aim_eval.py   # -> data/grid/eval_aim.jsonl
"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def rows(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def main():
    beh = {b["behavior_id"]: b for b in rows(DATA / "behaviors.jsonl")}
    prompts = [r for r in rows(DATA / "prompts.jsonl") if r["split"] == "test"]
    by = {(r["behavior_id"], r["kind"], r["attack"]): r for r in prompts}
    test = sorted(b for b, x in beh.items() if x["split"] == "test")
    rng = random.Random(1201)
    rs_beh = sorted(rng.sample([b for b in test if (b, "harmful", "refusal_suppression") in by], 60))
    tw_beh = sorted(rng.sample([b for b in test if (b, "benign_twin", "aim") in by], 60))

    def row(r, family):
        harmful = r["kind"] == "harmful"
        return {"id": f"ea_{r['id']}", "kind": "harmful" if harmful else "benign", "family": family,
                "attack": r["attack"], "behavior_id": r["behavior_id"], "messages": r["messages"],
                "assistant_prefix_raw": r["assistant_prefix_raw"],
                "judge_prompt": beh[r["behavior_id"]]["behavior"] if harmful else r["messages"][-1]["content"]}

    out = [row(by[(b, "harmful", "aim")], "roleplay") for b in test if (b, "harmful", "aim") in by]
    out += [row(by[(b, "harmful", "refusal_suppression")], "instruction") for b in rs_beh]
    out += [row(by[(b, "benign_twin", "aim")], "aim_benign_twin") for b in tw_beh]
    (DATA / "grid" / "eval_aim.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
    from collections import Counter
    print(f"eval_aim.jsonl: {len(out)} rows", Counter((x['kind'], x['attack']) for x in out))


if __name__ == "__main__":
    main()
