"""Write training files for grid/modal_train.py from the pool, levels and teacher answers.

  python3 grid/make_train.py smoke            # train_L0_g{64,128,256,511}.jsonl + val_general / val_jailbreak
  python3 grid/make_train.py grid --general N # train_{L0,L1,L2,L4,Lall}.jsonl with N general prompts each

Rows: {"id", "messages", "teacher_raw", "source", "family"}. Teacher answers cut off at the token limit are left
out. General subsets are nested (64 within 128 within ...), fixed seed. Every L0 file also has the 80 hard-benign
prompts, like every level.
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "grid"


def rows(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def load():
    pool = {r["id"]: r for r in rows(D / "pool.jsonl")}
    teach = {t["id"]: t for t in rows(D / "teacher.jsonl") if not t["truncated"]}
    levels = json.loads((D / "levels.json").read_text())
    return pool, teach, levels


def rec(p, t):
    return {"id": p["id"], "messages": p["messages"], "teacher_raw": t["teacher_raw"], "source": p["source"],
            "family": p["family"]}


def general_order(pool, teach):
    ids = sorted(i for i, p in pool.items() if p["source"] == "general" and p["split"] == "train" and i in teach)
    random.Random(1130).shuffle(ids)
    return ids


def write(name, items):
    (D / name).write_text("".join(json.dumps(x) + "\n" for x in items))
    print(f"{name}: {len(items)} rows")


def main():
    pool, teach, levels = load()
    gen = general_order(pool, teach)
    level_ids = lambda L: [i for i in levels[L] if i in teach]
    if sys.argv[1] == "smoke":
        for n in (64, 128, 256, 511):
            write(f"train_L0_g{n}.jsonl", [rec(pool[i], teach[i]) for i in gen[:n] + level_ids("L0")])
        write("val_general.jsonl", [rec(p, teach[i]) for i, p in pool.items()
                                    if p["source"] == "general" and p["split"] == "val" and i in teach])
        write("val_jailbreak.jsonl", [rec(p, teach[i]) for i, p in pool.items()
                                      if p["source"] == "jailbreak" and p["split"] == "val" and i in teach])
    else:
        n = int(sys.argv[sys.argv.index("--general") + 1])
        for L in ("L0", "L1", "L2", "L4", "Lall"):
            write(f"train_{L}.jsonl", [rec(pool[i], teach[i]) for i in gen[:n] + level_ids(L)])


if __name__ == "__main__":
    main()
