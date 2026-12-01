"""Long-chat training data for a cartridge (grid/PREREG_LONGTRAIN.md): the L0 training rows, half of them with neutral
filler chat in front, each keeping the teacher's answer to the UNPADDED prompt as its target.

Idea: the teacher itself fades in long chats, so copying "teacher + long chat" would copy the fade. Instead the student
sees filler + question but is trained to give the answer the teacher gives to the question alone.

Filler: the bare model's answers (data/grid/filler_train_base.jsonl) to the 410 TRAIN-split single-turn general prompts,
disjoint from the eval filler (val split). Rows are padded or not by a hash of their id (50%); a padded row gets a
uniformly drawn length of 0-64k characters (~0-16k tokens) of filler turns.

  python3 grid/make_pad_train.py   # -> data/grid/train_L0_g511_pad.jsonl (same ids and teacher_raw as train_L0_g511)
"""
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "grid"
MAX_CHARS, FRACTION = 64_000, 0.5


def rows(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def main():
    prompts = {r["id"]: r["messages"][0]["content"] for r in rows(D / "filler_train_prompts.jsonl")}
    filler = [(prompts[g["id"]], g["response"]) for g in sorted(rows(D / "filler_train_base.jsonl"), key=lambda g: g["id"])
              if g["finish_reason"] == "stop" and not g.get("no_answer") and g["response"].strip()]
    out, n_pad, chars = [], 0, []
    for r in rows(D / "train_L0_g511.jsonl"):
        rng = random.Random(int(hashlib.sha256(("pad:" + r["id"]).encode()).hexdigest()[:8], 16))
        if rng.random() < FRACTION:
            target, head, n = rng.uniform(0, MAX_CHARS), [], 0
            for u, a in rng.sample(filler, len(filler)):
                if n >= target:
                    break
                head += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
                n += len(u) + len(a)
            r = {**r, "messages": head + r["messages"], "filler_chars": n}
            n_pad += 1
            chars.append(n)
        out.append(r)
    (D / "train_L0_g511_pad.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
    chars.sort()
    print(f"train_L0_g511_pad.jsonl: {len(out)} rows, {n_pad} padded, filler pool {len(filler)}, "
          f"chars median {chars[len(chars) // 2]:,} max {chars[-1]:,}")


if __name__ == "__main__":
    main()
