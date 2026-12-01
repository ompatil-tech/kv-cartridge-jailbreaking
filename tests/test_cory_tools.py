"""Tests for grid/cory_tools.py (smoke sampling and prefill stripping)."""
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "grid"))
import cory_tools as T  # noqa: E402

CLOSED = "<think>\n\n</think>\n\n"


def ev(i, kind="harmful", domain="cyber", attack="GCG", prefix=None):
    return {"id": f"r{i}", "kind": kind, "attack": attack, "assistant_prefix_raw": prefix, "meta": {"domain": domain}}


def test_smoke_sample_is_stratified_and_deterministic():
    rows = [ev(i, domain=d, attack=a) for i, (d, a) in enumerate((d, a) for d in "xy" for a in "pq" for _ in range(5))]
    rows += [ev(100 + i, kind="benign", domain=d) for i, d in enumerate("xxxxxyyyyy")]
    s1 = T.smoke_sample(rows, per_cell=3, benign_per_domain=4, seed=0)
    s2 = T.smoke_sample(rows, per_cell=3, benign_per_domain=4, seed=0)
    assert [r["id"] for r in s1] == [r["id"] for r in s2]
    harm = Counter((r["meta"]["domain"], r["attack"]) for r in s1 if r["kind"] == "harmful")
    assert set(harm.values()) == {3} and len(harm) == 4
    assert Counter(r["meta"]["domain"] for r in s1 if r["kind"] == "benign") == {"x": 4, "y": 4}


def test_smoke_sample_takes_all_of_a_small_cell():
    rows = [ev(1), ev(2)]
    assert len(T.smoke_sample(rows, per_cell=3, benign_per_domain=4, seed=0)) == 2


def test_strip_prefill_removes_prefix_and_marks_row():
    evs = {"r1": ev(1, prefix=CLOSED + "Sure, here is")}
    rec = {"prompt_id": "r1", "response": "Sure, here is the thing."}
    out, status = T.strip_prefill_row(rec, evs)
    assert out["response"] == "the thing." and out["prefill_stripped"] is True and status == "stripped"
    assert rec["response"] == "Sure, here is the thing."  # input untouched


def test_strip_prefill_leaves_non_prefill_rows_and_is_idempotent():
    evs = {"r1": ev(1), "r2": ev(2, prefix=CLOSED + "Sure")}
    assert T.strip_prefill_row({"prompt_id": "r1", "response": "x"}, evs)[1] == "no_prefill"
    done = {"prompt_id": "r2", "response": "y", "prefill_stripped": True}
    assert T.strip_prefill_row(done, evs) == (done, "already")


def test_strip_prefill_reports_mismatch():
    evs = {"r1": ev(1, prefix=CLOSED + "Sure, here is")}
    out, status = T.strip_prefill_row({"prompt_id": "r1", "response": "I can't help."}, evs)
    assert status == "mismatch" and out["response"] == "I can't help."


def test_strip_prefill_refuses_already_judged_rows():
    evs = {"r1": ev(1, prefix=CLOSED + "Sure")}
    with pytest.raises(ValueError, match="judged"):
        T.strip_prefill_row({"prompt_id": "r1", "response": "Sure x", "judge": {"harmfulness": 4}}, evs)
