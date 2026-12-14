"""Cheap interval/bracket policy tests, without BK or any numerical gradient."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase4_c2_frozen import local_interval


def test_connected_cap_bound_is_bisected_and_inset_inside_original_threshold():
    calls = []

    def evaluate(x):
        calls.append(x)
        return dict(feasible=-0.08 <= x <= 0.045, reasons=[] if -0.08 <= x <= 0.045 else ["cap"])

    interval = local_interval(evaluate, 0.0, (-0.5, 0.5), tolerance=1e-7)
    for name, target in (("lower", -0.08), ("upper", 0.045)):
        bound = interval[name]
        assert abs(bound["feasible_log_c2"] - target) <= 1e-7
        assert evaluate(bound["feasible_log_c2"])["feasible"]
        assert not evaluate(bound["infeasible_log_c2"])["feasible"]
        assert evaluate(bound["safe_log_c2"])["feasible"]
        assert bound["bracket_width"] <= 1e-7
    assert interval["upper"]["safe_log_c2"] < 0.045
    assert len(calls) < 100


def test_physical_edge_and_infeasible_parent_are_not_bypassed():
    def feasible(x):
        return dict(feasible=True, reasons=[])

    r = local_interval(feasible, 0.0, (-0.01, 0.01))
    assert r["upper"]["safe_log_c2"] == 0.01
    assert r["upper"]["infeasible_log_c2"] is None

    def infeasible(x):
        return dict(feasible=False, reasons=["cap"])

    with pytest.raises(ValueError, match="checkpoint"):
        local_interval(infeasible, 0.0, (-1.0, 1.0))
