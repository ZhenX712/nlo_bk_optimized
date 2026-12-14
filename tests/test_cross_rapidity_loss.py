"""Experimental ordering sign, support and compatibility with one BK result."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from nlo_torch.spectral_refiner import BKSpectralLossResult, CrossRapiditySpectralLoss

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cross_rapidity_network_finetuning import JointLoss, reasons


def test_ordering_sign_and_exact_zero_outside_window():
    k = torch.tensor([0.2, 2.0, 4.0, 8.0, 11.0, 40.0], dtype=torch.float64)
    y = torch.tensor([2.0, 4.0, 6.0, 8.0, 10.0], dtype=torch.float64)
    s = torch.ones((5, len(k)), dtype=torch.float64)
    s[1] = torch.tensor([0.1, 1.2, 0.7, 0.8, 1.3, 0.01], dtype=torch.float64)
    s.requires_grad_()
    result = CrossRapiditySpectralLoss(k)(s, y)
    result.loss.backward()
    assert result.metrics["violations"] == 2 and result.loss > 0
    assert torch.equal(s.grad[0], -s.grad[1])
    assert s.grad[0, 2] > 0 and s.grad[1, 2] < 0
    assert torch.equal(s.grad[:, [0, -1]], torch.zeros((5, 2), dtype=torch.float64))
    assert torch.equal(s.grad[2:], torch.zeros_like(s.grad[2:]))
    # A permitted equality has exactly zero loss/cotangent, no enforced gap.
    equal = torch.ones_like(s, requires_grad=True)
    out = CrossRapiditySpectralLoss(k)(equal, y)
    out.loss.backward()
    assert out.loss == 0 and torch.count_nonzero(equal.grad) == 0


def test_new_objective_fp64_directional_derivative():
    torch.manual_seed(31)
    k = torch.linspace(2.0, 10.0, 9, dtype=torch.float64)
    y = torch.tensor([2.0, 4.0], dtype=torch.float64)
    s = torch.stack((torch.full_like(k, 0.03), torch.linspace(0.01, 0.02, 9, dtype=k.dtype)))
    s.requires_grad_()
    objective = CrossRapiditySpectralLoss(k)
    direction = torch.randn_like(s)
    g = torch.autograd.grad(objective(s, y).loss, s)[0]
    h = 1e-7
    fd = (objective(s + h * direction, y).loss - objective(s - h * direction, y).loss) / (2 * h)
    assert torch.allclose(fd, (g * direction).sum(), rtol=1e-8, atol=1e-8)
    with pytest.raises(ValueError, match="FP64"):
        objective(s.float(), y)
    with pytest.raises(ValueError, match="FP64"):
        objective.float()(s, y)


def test_wrapper_does_not_repeat_evolution_or_backward():
    class CountedBK(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.k = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float64)
            self.calls = self.reverse = 0

        def forward(self, n):
            self.calls += 1
            state = n * 2
            state.register_hook(self.reverse_hook)
            spectrum = torch.stack([state, 0.8 * state, state, state, state])
            loss = state.square().sum()
            return BKSpectralLossResult(
                loss,
                loss,
                2 * loss,
                spectrum,
                n.new_tensor([2.0, 4.0, 6.0, 8.0, 10.0]),
                torch.arange(5),
                {},
                loss.expand(5),
                loss.expand(5),
                SimpleNamespace(N=state),
                {},
            )

        def reverse_hook(self, g):
            self.reverse += 1
            return g

    layer = CountedBK()
    joint = JointLoss(layer, 0.2)
    n = torch.tensor([0.01, 0.02, 0.03], dtype=torch.float64, requires_grad=True)
    # Only the production profiling synchronization is replaced in this CPU unit test.
    from unittest.mock import patch

    with patch("cross_rapidity_network_finetuning.old.sync"):
        out = joint(n)
    (n.square().sum() + out.total_loss).backward()
    assert layer.calls == 1 and layer.reverse == 1
    assert joint.forward_calls == 1 and torch.isfinite(n.grad).all()


def test_new_joint_score_supersedes_old_score_but_preserves_cap_and_primary():
    import copy

    primary = dict(total=20.0, y=[2.0, 4.0, 6.0, 8.0, 10.0])
    for key in [
        "floor_violations",
        "strict_violations",
        "rising_intervals",
        "flat_intervals",
        "per_positivity",
        "per_monotonicity",
    ]:
        primary[key] = [1] * 5
    before = dict(
        primary=primary,
        cross=dict(loss=0.1, violations=10, maximum_violation=0.4),
        joint_spectral_loss=24.0,
    )
    after = copy.deepcopy(before)
    after["primary"]["total"] = 19.0
    after["cross"].update(loss=0.08, violations=9, maximum_violation=0.3)
    after["joint_spectral_loss"] = 22.2
    audit = dict(passed=True, chi2_cap_pass=True)
    # Old data+primary score increases 0.001; new joint score decreases 0.003.
    assert not reasons(before, after, audit, 2.0, 2.006, 0.005)
    audit["chi2_cap_pass"] = False
    assert "original_initial_hard_conditions" in reasons(before, after, audit, 2.0, 2.006, 0.005)
    audit["chi2_cap_pass"] = True
    after["primary"]["total"] = 21.0
    assert "BK_loss_not_decreased" in reasons(before, after, audit, 2.0, 2.006, 0.005)
