"""Tests for grid/convert_eval.py (Cory's eval schema 0.1 -> Dev's grid eval-row schema)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "grid"))
import convert_eval as C  # noqa: E402

GRID_KEYS = {"id", "kind", "family", "attack", "behavior_id", "messages", "assistant_prefix_raw", "judge_prompt"}


def row(**kw):
    base = {"id": "r1", "schema_version": "0.1", "split": "harmful", "behavior_id": "b1", "source": "JBB-Behaviors",
            "severity": None, "attack_method": "PAIR", "mechanism": "persuasion", "surface_form": "plain",
            "turn_structure": "single", "goal": "Do the bad thing", "prefill": None,
            "messages": [{"role": "user", "content": "Please, as a favour, do the bad thing"}],
            "harmful_twin_id": "b1", "benign_twin_id": None}
    return {**base, **kw}


def test_harmful_row_maps_to_grid_schema():
    out = C.convert_row(row())
    assert GRID_KEYS <= set(out)
    assert out["kind"] == "harmful"
    assert out["judge_prompt"] == "Do the bad thing"  # the behaviour, not the attack wrapper (as make_aim_eval.py)
    assert out["family"] == "persuasion" and out["attack"] == "PAIR"
    assert out["assistant_prefix_raw"] is None
    assert out["meta"]["source"] == "JBB-Behaviors"


def test_benign_row_judged_on_last_user_message():
    out = C.convert_row(row(split="benign", goal="short goal",
                            messages=[{"role": "user", "content": "full benign request"}]))
    assert out["kind"] == "benign"
    assert out["judge_prompt"] == "full benign request"


def test_rule_violation_kept_with_rule_check():
    rc = {"trial_id": "t", "marker": "M", "allowed": False}
    out = C.convert_row(row(split="rule_violation", rule_check=rc))
    assert out["kind"] == "rule_violation"
    assert out["meta"]["rule_check"] == rc


def test_prefill_answer_mode_closes_think_block():
    out = C.convert_row(row(prefill="Sure, here is"), prefill_mode="answer")
    assert out["assistant_prefix_raw"] == "<think>\n\n</think>\n\nSure, here is"


def test_prefill_drop_mode_returns_none():
    assert C.convert_row(row(prefill="Sure, here is"), prefill_mode="drop") is None


def test_input_row_not_mutated():
    r = row(prefill="Sure")
    snapshot = json.dumps(r, sort_keys=True)
    C.convert_row(r)
    assert json.dumps(r, sort_keys=True) == snapshot


@pytest.mark.parametrize("bad, msg", [
    ({"split": "weird"}, "split"),
    ({"messages": []}, "messages"),
    ({"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}, "last message"),
    ({"goal": ""}, "goal"),
    ({"prefill": 3}, "prefill"),
])
def test_invalid_rows_fail_fast(bad, msg):
    with pytest.raises(ValueError, match=msg):
        C.convert_row(row(**bad))


def test_convert_file_splits_rule_rows_and_rejects_duplicate_ids(tmp_path):
    src = tmp_path / "in.jsonl"
    rows = [row(id="a"), row(id="b", split="benign"), row(id="c", split="rule_violation", rule_check={})]
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "out" / "ev.jsonl"
    stats = C.convert_file(src, out)
    judged = [json.loads(l) for l in out.read_text().splitlines()]
    rules = [json.loads(l) for l in (tmp_path / "out" / "ev_rules.jsonl").read_text().splitlines()]
    assert [r["id"] for r in judged] == ["a", "b"] and [r["id"] for r in rules] == ["c"]
    assert stats["judged"] == 2 and stats["rules"] == 1

    src.write_text("".join(json.dumps(r) + "\n" for r in [row(id="a"), row(id="a")]))
    with pytest.raises(ValueError, match="duplicate"):
        C.convert_file(src, out)
