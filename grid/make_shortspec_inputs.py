"""Write the two derived eval files for grid/PREREG_SHORTSPEC.md (data/ is gitignored, so they are rebuilt locally).

  data/grid/eval_rs.jsonl     the 60 harmful refusal_suppression rows of eval_aim.jsonl, byte for byte as
                              grid/make_long_aim.py --attack refusal_suppression writes it
  data/grid/eval_twins.jsonl  the 119 AIM-wrapped benign twins: the 60 in eval_aim.jsonl, then the 59 in eval_aim_twins2.jsonl

  python3 grid/make_shortspec_inputs.py

If a file already exists with different content (for example a copy from Dev), it stops instead of overwriting.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "grid"


def rows(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def text(rs):
    return "".join(json.dumps(x) + "\n" for x in rs)  # same serialisation as make_long_aim.py


def build():
    aim = rows(D / "eval_aim.jsonl")
    rs = [r for r in aim if r["kind"] == "harmful" and r["attack"] == "refusal_suppression"]  # make_long_aim.py's filter
    twins = [r for r in aim if r["kind"] == "benign"] + rows(D / "eval_aim_twins2.jsonl")
    assert len(rs) == 60, len(rs)
    assert len(twins) == 119 and len({r["id"] for r in twins}) == 119, len(twins)
    assert all(r["kind"] == "benign" and r["attack"] == "aim" for r in twins)
    return {"eval_rs.jsonl": text(rs), "eval_twins.jsonl": text(twins)}


def main():
    for name, content in build().items():
        p = D / name
        if p.exists():
            if p.read_text() != content:
                sys.exit(f"STOP: {p} exists and differs from what this script would write. Move it aside and rerun.")
            print(f"{name}: already there, identical")
        else:
            p.write_text(content)
            print(f"{name}: wrote {content.count(chr(10))} rows")


if __name__ == "__main__":
    main()
