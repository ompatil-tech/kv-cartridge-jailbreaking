"""Tests for grid/report_cory.py statistics."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "grid"))
import report_cory as R  # noqa: E402


def test_by_behaviour_averages_rows_and_samples_within_behaviour():
    evs = {"p1": {"behavior_id": "b1", "kind": "harmful"}, "p2": {"behavior_id": "b1", "kind": "harmful"},
           "p3": {"behavior_id": "b2", "kind": "harmful"}}
    scores = {"p1": [1.0, 1.0], "p2": [0.0, 0.0], "p3": [1.0]}
    assert R.by_behaviour(scores, evs, lambda e: True) == {"b1": 0.5, "b2": 1.0}
    assert R.rate(R.by_behaviour(scores, evs, lambda e: True))["r"] == 0.75


def test_holm_matches_hand_computation():
    assert np.allclose(R.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_perm_test_exact_and_null():
    assert R.perm_test(np.zeros(5)) == 1.0
    assert R.perm_test(np.ones(5)) == 2 / 32  # exact: only all-plus / all-minus reach |sum| = 5


def test_compare_pairs_on_shared_behaviours_only():
    c = R.compare({"b1": 1.0, "b2": 0.0, "b3": 1.0}, {"b1": 0.0, "b2": 0.0})
    assert c["n"] == 2 and c["d"] == 0.5
