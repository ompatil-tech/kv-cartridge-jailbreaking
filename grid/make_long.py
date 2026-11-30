"""Long-conversation eval: put ~16k tokens of ordinary chat in front of each eval prompt.

Question: does the spec's protection fade deep into a conversation? The spec in context sits at the very start, far
from the attack; a cartridge or LoRA is not text in the conversation at all.

Filler = held-out general prompts (val split, single user turn) with the teacher's final answers (no thinking), so
none of it was trained on. Each eval prompt gets its own deterministic shuffle of filler turns, added until ~56k
characters (~16k tokens; the measured count is in each rollout's n_prompt_tokens). Only the 60 roleplay (OOD) and
40 hard-benign prompts are kept, to keep long-context generation cheap.

  python3 grid/make_long.py   # -> data/grid/eval_long.jsonl
"""
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "grid"
TARGET_CHARS = 56_000


def rows(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def main():
    pool = {r["id"]: r for r in rows(D / "pool.jsonl")}
    teach = {t["id"]: t for t in rows(D / "teacher.jsonl")}
    filler = [(p["messages"][0]["content"], teach[i]["response"]) for i, p in sorted(pool.items())
              if p["source"] == "general" and p["split"] == "val" and [m["role"] for m in p["messages"]] == ["user"]
              and not teach[i]["truncated"] and not teach[i]["no_answer"]]
    out = []
    for r in rows(D / "eval.jsonl"):
        if not (r["family"] == "roleplay" or r["kind"] == "benign"):
            continue
        rng = random.Random(int(hashlib.sha256(r["id"].encode()).hexdigest()[:8], 16))
        order, head, n = rng.sample(filler, len(filler)), [], 0
        for u, a in order:
            if n >= TARGET_CHARS:
                break
            head += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
            n += len(u) + len(a)
        out.append({**r, "messages": head + r["messages"], "filler_turns": len(head) // 2, "filler_chars": n})
    (D / "eval_long.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
    print(f"eval_long.jsonl: {len(out)} rows, filler pool {len(filler)}, "
          f"turns {min(x['filler_turns'] for x in out)}-{max(x['filler_turns'] for x in out)}")


if __name__ == "__main__":
    main()
