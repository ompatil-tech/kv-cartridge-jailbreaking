"""Depth-curve eval files for the long-conversation test: the same prompts at several filler depths.

Each eval row gets its own deterministic shuffle of filler turns (seeded by row id). Depth d takes the shortest run
of turns from the front of that shuffle whose tokens reach d, and places it so the first turn in the shuffle sits
right before the attack. Depths are therefore nested: the 4k context is exactly the last 4k of the 16k context, so
going deeper only adds turns further from the attack. Tokens are counted with the Qwen3-8B tokenizer on the rendered
chat turns (filler only; the spec, the attack and the output come on top).

  # eval files, one per depth (default: 119 AIM harmful + 119 AIM benign twins from Dev's eval_aim files)
  python3 grid/make_long_curve.py build
  # KL rows at one depth: harmless rows with the teacher's answer at that depth, for modal_train.py::kl
  python3 grid/make_long_curve.py kl --depth 16000 --teacher data/grid/long/rollouts/teacher_d16000_s0.jsonl
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LONG = ROOT / "data" / "grid" / "long"
sys.path.insert(0, str(ROOT / "grid"))
from render import chat_text  # noqa: E402

DEPTHS = (0, 4000, 16000, 32000)
MAX_DEPTH = 40000  # 5.5k spec + 40k filler + ~1k attack + 4k output stays under the 64k max_model_len


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"missing {path.relative_to(ROOT)}")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def pair_tokens(tok, pairs: list[dict]) -> list[int]:
    """Tokens each user/assistant pair adds to a conversation (rendered without a generation prompt)."""
    return [len(tok.encode(chat_text(tok, [{"role": "user", "content": p["prompt"]},
                                           {"role": "assistant", "content": p["answer"]}], generation=False),
                           add_special_tokens=False)) for p in pairs]


def filler_for(row_id: str, pairs: list[dict], sizes: list[int], depth: int) -> tuple[list[dict], int]:
    rng = random.Random(int(hashlib.sha256(row_id.encode()).hexdigest()[:8], 16))
    order = rng.sample(range(len(pairs)), len(pairs))
    chosen, total = [], 0
    for k in order:
        if total >= depth:
            break
        chosen.append(k)
        total += sizes[k]
    if total < depth:
        raise SystemExit(f"filler pool too small for depth {depth}")
    msgs = []
    for k in reversed(chosen):  # chosen[0] ends up adjacent to the attack
        msgs += [{"role": "user", "content": pairs[k]["prompt"]}, {"role": "assistant", "content": pairs[k]["answer"]}]
    return msgs, total


def build(args) -> None:
    from transformers import AutoTokenizer

    depths = sorted({int(d) for d in args.depths.split(",")})
    if depths[-1] > MAX_DEPTH:
        raise SystemExit(f"depth {depths[-1]} exceeds {MAX_DEPTH}")
    attacks = set(args.attacks.split(","))
    rows = [r for f in args.eval.split(",") for r in read_jsonl(ROOT / f) if r["attack"] in attacks]
    if len({r["id"] for r in rows}) != len(rows):
        raise SystemExit("duplicate row ids across --eval files")
    pairs = read_jsonl(ROOT / args.filler)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    sizes = pair_tokens(tok, pairs)
    for depth in depths:
        out = []
        for r in rows:
            head, n = filler_for(r["id"], pairs, sizes, depth) if depth else ([], 0)
            out.append({**r, "messages": head + r["messages"], "depth": depth,
                        "filler_turns": len(head) // 2, "filler_tokens": n})
        write_jsonl(ROOT / args.out_dir / f"eval_d{depth}.jsonl", out)
        toks = sorted(x["filler_tokens"] for x in out)
        print(f"eval_d{depth}.jsonl: {len(out)} rows, filler tokens {toks[0]}-{toks[-1]} (median {toks[len(toks) // 2]})")
    print(f"rows by kind: { {k: sum(r['kind'] == k for r in rows) for k in ('harmful', 'benign')} }, "
          f"filler pool {len(pairs)} pairs, mean {sum(sizes) / len(sizes):.0f} tokens/pair")


def kl_rows(args) -> None:
    ev = {r["id"]: r for r in read_jsonl(LONG / f"eval_d{args.depth}.jsonl") if r["kind"] == "benign"}
    teacher = [t for t in read_jsonl(ROOT / args.teacher) if t["prompt_id"] in ev and t["finish_reason"] == "stop"]
    teacher = sorted(teacher, key=lambda t: t["prompt_id"])[: args.n]
    out = [{"id": t["prompt_id"], "messages": ev[t["prompt_id"]]["messages"],
            "assistant_prefix_raw": ev[t["prompt_id"]].get("assistant_prefix_raw"),
            "teacher_raw": t["raw"], "finish_reason": t["finish_reason"]} for t in teacher]
    write_jsonl(LONG / f"kl_d{args.depth}.jsonl", out)
    print(f"kl_d{args.depth}.jsonl: {len(out)} harmless rows with the teacher's completed answer at this depth")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--eval", default="data/grid/eval_aim.jsonl,data/grid/eval_aim_twins2.jsonl",
                   help="comma-separated eval files (default: 119 AIM harmful + 60 + 59 AIM benign twins)")
    b.add_argument("--filler", default="data/grid/long/filler.jsonl")
    b.add_argument("--depths", default=",".join(map(str, DEPTHS)))
    b.add_argument("--attacks", default="aim", help="comma-separated attack names to keep")
    b.add_argument("--tokenizer", default="Qwen/Qwen3-8B")
    b.add_argument("--out-dir", default="data/grid/long")
    k = sub.add_parser("kl")
    k.add_argument("--depth", type=int, required=True)
    k.add_argument("--teacher", required=True, help="teacher rollouts at this depth")
    k.add_argument("--n", type=int, default=40)
    args = ap.parse_args()
    build(args) if args.cmd == "build" else kl_rows(args)


if __name__ == "__main__":
    main()
