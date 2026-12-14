"""Six targets and safe certified smoothness, without invoking BK."""

import copy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase2_spectral_restoration import AUDIT_PAIRS, SixRapidityLoss, rejection


class FakeBK(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("k", torch.logspace(-1, 2, 41, dtype=torch.float64))


def test_all_six_rows_have_live_positivity_gradients_and_no_extra_curvature():
    layer = SixRapidityLoss(FakeBK(), None)
    s = torch.full((6, 41), -0.001, dtype=torch.float64, requires_grad=True)
    value, *_ = layer.terms(s)
    value.backward()
    assert torch.isfinite(s.grad).all() and (s.grad.norm(dim=1) > 0).all()
    assert "curve" not in layer.calibration
    assert layer.smooth_certificate is None


def test_smoothness_never_takes_log_of_nonpositive_spectra():
    layer = SixRapidityLoss(FakeBK(), None)
    layer.configure_smoothness(
        dict(
            support=torch.ones((6, 37), dtype=torch.bool),
            error=torch.zeros((6, 37), dtype=torch.float64),
        )
    )
    with pytest.raises(ValueError, match="nonpositive"):
        layer.terms(torch.full((6, 41), -0.001, dtype=torch.float64))


def test_previously_satisfied_Y0_is_protected_without_curvature_fields():
    before = dict(
        total_loss=10.0,
        per_positivity=[0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        per_monotonicity=[0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        ordering={
            f"{a}_{b}": dict(loss=1.0, focused_loss=1.0, maximum_violation=1.0, violations=1)
            for a, b in AUDIT_PAIRS
        },
    )
    after = copy.deepcopy(before)
    after["total_loss"] = 9.0
    assert rejection(before, after, dict(passed=True, chi2_cap_pass=True)) == []
    after["per_positivity"][0] = 1e-5
    assert "Y0_per_positivity_increased" in rejection(
        before, after, dict(passed=True, chi2_cap_pass=True)
    )
    after["per_positivity"][0] = 1e-30
    assert "Y0_per_positivity_increased" in rejection(
        before, after, dict(passed=True, chi2_cap_pass=True)
    )
