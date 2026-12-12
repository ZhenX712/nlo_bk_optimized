"""Regression tests for experimental trust controls and residual protection."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np
import pytest
import torch
from physical_search import ABS, REL, SITES, caps, check_limits, shape_checks
from verify_constrained_candidates import gamma_extrema_audit


@pytest.mark.parametrize(
    "linear,actual,allowed", [(1.0, 1.0, True), (1.001, 0.9, False), (0.99, 1.001, False)]
)
def test_control_both_linear_and_nonlinear(linear, actual, allowed):
    result = check_limits(dict(Jdu_L2=linear, delta_N_L2=actual), 1.0, "B", {})
    assert (max(result.values()) <= 1.0) == allowed


def test_relative_cap_is_shared_and_independent_of_logit_radius():
    assert caps("A_relative") == caps("B_relative") == dict(delta_N_L2=ABS, **REL)
    assert caps("A_adaptive") == caps("B_adaptive") == {}
    x = dict(du_L2=3, Jdu_L2=ABS / 2, delta_N_L2=ABS / 2, **REL)
    x["relative_L2"] *= 1.01
    for metric in "AB":
        assert max(check_limits(x, 3.0, metric, caps(metric)).values()) <= 1.0
        assert max(check_limits(x, 3.0, metric, caps(metric + "_relative")).values()) > 1.0


def test_worse_signed_site_rejected_even_with_better_shape():
    a = np.full((8, 8001), -0.5)
    b = a.copy()
    old = {"by_y": [dict(strict_decrease_violations=1, slope_max=0.7, shape=0.3) for i in range(8)]}
    new = {"by_y": [dict(strict_decrease_violations=1, slope_max=0.6, shape=0.1) for i in range(8)]}
    for i, j in SITES:
        a[i, j] = 0.03
    assert not shape_checks(old, new, a, b)[0]
    i, j = SITES[-1]
    b[i, j] = 0.031
    assert any("local restoration" in s for s in shape_checks(old, new, a, b)[0])
    new["by_y"][6]["shape"] = 0.3
    assert any("shape restoration" in s for s in shape_checks(old, new, a, b)[0])


def test_extrema_exchange_is_observational():
    x = torch.linspace(np.log(1.0e-6), np.log(1.0e4), 154, dtype=torch.float64)
    offset = x - 0.123
    n = torch.exp(-20.0 + 0.4 * x + 0.02 * offset**2 - 0.001 * offset**4)
    points = []
    report = gamma_extrema_audit(x.exp(), n, failed_log_r=points)
    assert report == gamma_extrema_audit(x.exp(), n)
    assert not report["passed"] and report["violations"] == len(points)
    assert min(abs(np.array(points) - 0.123)) < 1e-7
