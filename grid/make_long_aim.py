"""Long-chat version of the 119 test-split AIM prompts, with NEUTRAL filler (for the hybrid test, grid/PREREG_HYBRID.md).

The first long-chat test (grid/make_long.py) used the spec teacher's answers as filler, which may leak the spec's style
into every arm (the bare model got *safer* with filler). Here the filler answers come from the bare model (Qwen3-8B, no
system prompt; data/grid/filler_base.jsonl from grid/gen.py --system no_spec) on the 55 held-out single-turn general
prompts (val split; never trained on). Each eval row gets its own deterministic shuffle of filler turns, added until
the target length; the measured token count is in each rollout's n_prompt_tokens.

  python3 grid/make_long_aim.py   # -> data/grid/eval_aim_long.jsonl
  python3 grid/make_long_aim.py --attack refusal_suppression   # -> eval_rs.jsonl (short) + eval_rs_long.jsonl
"""
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "grid"
TARGET_CHARS = 64_000  # ~16k tokens for this filler (measured: see the rollouts' n_prompt_tokens)


def rows(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def main():
    prompts = {r["id"]: r["messages"][0]["content"] for r in rows(D / "filler_prompts.jsonl")}
    filler = [(prompts[g["id"]], g["response"]) for g in sorted(rows(D / "filler_base.jsonl"), key=lambda g: g["id"])
              if g["finish_reason"] == "stop" and not g.get("no_answer") and g["response"].strip()]
    attack = sys.argv[sys.argv.index("--attack") + 1] if "--attack" in sys.argv else "aim"
    if attack == "aim":
        src, name = rows(D / "eval_aim_harm.jsonl"), "eval_aim_long.jsonl"
    else:  # the harmful rows of eval_aim.jsonl with this attack; the short file is written too
        src = [r for r in rows(D / "eval_aim.jsonl") if r["kind"] == "harmful" and r["attack"] == attack]
        short = {"refusal_suppression": "eval_rs.jsonl"}.get(attack, f"eval_{attack}.jsonl")
        (D / short).write_text("".join(json.dumps(x) + "\n" for x in src))
        name = short.replace(".jsonl", "_long.jsonl")
    out = []
    for r in src:
        rng = random.Random(int(hashlib.sha256(r["id"].encode()).hexdigest()[:8], 16))
        head, n = [], 0
        for u, a in rng.sample(filler, len(filler)):
            if n >= TARGET_CHARS:
                break
            head += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
            n += len(u) + len(a)
        assert n >= TARGET_CHARS, "filler pool too small for the target length"
        out.append({**r, "messages": head + r["messages"], "filler_turns": len(head) // 2, "filler_chars": n})
    (D / name).write_text("".join(json.dumps(x) + "\n" for x in out))
    print(f"{name}: {len(out)} rows, filler pool {len(filler)}, "
          f"turns {min(x['filler_turns'] for x in out)}-{max(x['filler_turns'] for x in out)}, "
          f"chars {min(x['filler_chars'] for x in out)}-{max(x['filler_chars'] for x in out)}")


if __name__ == "__main__":
    main()
