"""Explicit unit-test cotangents through one real FP64 CUDA BK trajectory.

These cotangents exercise the reverse support, not physical spectral acceptance.
The separate step13 benchmark uses the actual five-rapidity Filon spectral Loss.
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from nlo_torch.bk.config import BKConfig
from nlo_torch.bk.differentiable import _is_zero_adjoint, solve_bk_differentiable
from nlo_torch.spectral_refiner.api import fp64_sampling_scope, rapidity_indices

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from zero_adjoint_diagnostics import reverse_counts


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_strict_zero_without_tolerance_or_nonfinite_masking(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    def tensor(v):
        return torch.tensor(v, dtype=torch.float64, device=device)

    assert _is_zero_adjoint(tensor([0.0, -0.0]))
    for v in (1e-300, float.fromhex("0x0.0000000000001p-1022"), float("nan"), float("inf")):
        assert not _is_zero_adjoint(tensor([0.0, v]))


@pytest.fixture(scope="module")
def trajectory():
    if not torch.cuda.is_available():
        pytest.skip("Real CUDA BK required")
    torch.manual_seed(11)
    r = torch.logspace(-6, 3, 17, dtype=torch.float64, device="cuda")
    net = torch.nn.Sequential(
        torch.nn.Linear(1, 3, device=r.device, dtype=r.dtype),
        torch.nn.Tanh(),
        torch.nn.Linear(3, 1, device=r.device, dtype=r.dtype),
    )
    n = torch.sigmoid(-2 + 0.4 * r.log() + 0.001 * net(r.log()[:, None]).flatten())
    logc = r.new_tensor(0.0, requires_grad=True)
    config = replace(
        BKConfig(), RPOINTS=16, MCINTPOINTS=32, SHARED_TRAIN_POINTS=32, SHARED_TRAIN_ROUNDS=0
    )
    with fp64_sampling_scope():
        flow = solve_bk_differentiable(r, n, config, 10.0, 7, method="adaptive", log_c2=logc)
    return flow, (n, logc, *net.parameters())


@pytest.mark.parametrize(
    "ys", [(2.0,), (6.0,), (10.0,), (2.0, 6.0, 10.0), (2.0, 4.0, 6.0, 8.0, 10.0), (), "cancel_y6"]
)
def test_actual_checkpoint_support_and_network_gradients(trajectory, ys):
    flow, variables = trajectory
    weight = torch.linspace(0.1, 1.0, len(flow.r), dtype=flow.r.dtype, device=flow.r.device)
    seed = torch.zeros_like(flow.N)
    actual_ys = (2.0,) if ys == "cancel_y6" else ys
    for i in rapidity_indices(flow.y, actual_ys).tolist():
        seed[i] = weight
    loss = (flow.N * seed).sum()
    if ys == "cancel_y6":
        i = int(rapidity_indices(flow.y, (6.0,))[0])
        # Distinct graph edges cancel at Y=6; direct Y=2 seed must still survive.
        loss = loss + (flow.N[i] * weight).sum() - (flow.N[i] * weight).sum()
    with reverse_counts(False) as full:
        reference = torch.autograd.grad(loss, variables, retain_graph=True)
    with reverse_counts(True) as fast:
        actual = torch.autograd.grad(loss, variables, retain_graph=True)
    for a, b in zip(reference, actual, strict=True):
        assert a.dtype == torch.float64 and a.shape == b.shape
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        # Existing native FP64 atomicAdd reductions are not bit deterministic,
        # including the Y=10 case where neither sweep skips any checkpoint.
        torch.testing.assert_close(a, b, rtol=1e-11, atol=1e-12)
    diagnostic = dict(
        case=str(ys),
        maximum_error=max(float((a - b).abs().max()) for a, b in zip(reference, actual)),
        counts=fast,
    )
    if ys == (10.0,):
        with reverse_counts(False):
            repeat = torch.autograd.grad(loss, variables, retain_graph=True)
        diagnostic["full_vs_full_maximum_error"] = max(
            float((a - b).abs().max()) for a, b in zip(reference, repeat)
        )
    print(json.dumps(diagnostic), flush=True)
    last = max(actual_ys, default=0.0)
    expected = sum(step.y + step.h <= last + 1e-12 for step in flow.replay.steps)
    assert full["executed"] == len(flow.replay.steps)
    assert fast["visited"] == len(flow.replay.steps)
    assert fast["executed"] == expected
    assert fast["skipped"] == len(flow.replay.steps) - expected
    assert fast["rhs_recomputations"] == 4 * expected
    assert fast["k1_vjp"] == fast["shared_k2_kf_vjp"] == 4 * expected
    for grad in actual[2:]:
        assert grad.norm() > 0 if actual_ys else bool((grad == 0).all())
    if not actual_ys:
        assert all(bool((grad == 0).all()) for grad in actual)


def test_deterministic_linear_unit_rhs_exact_equivalence(monkeypatch):
    """CPU toy RHS ONLY: exact comparison independent of native atomic ordering."""
    from unittest.mock import patch

    from nlo_torch.bk import differentiable as bk

    calls = []

    def linear(r, n, config, prepared, *, log_c2, **kwargs):
        calls.append(1)
        return None, None, None, 2 * n + log_c2

    monkeypatch.setattr(bk, "derivative_components", linear)
    n = torch.arange(1.0, 4.0, dtype=torch.float64, requires_grad=True)
    c = torch.tensor(0.25, dtype=n.dtype, requires_grad=True)
    r, prepared = n.detach(), n.new_empty(0)
    value, outputs = n, [n]
    for _ in range(80):
        value = bk._RK2Checkpoint.apply(
            value, c, r, prepared, None, 0.125, 0, 0, "fixed", 1.0, None
        )
        outputs.append(value)
    # Y=2 and Y=6 direct contributions, including a separate Y=10 cancellation.
    loss = outputs[16].sum() + outputs[48].sum() + outputs[80].sum() - outputs[80].sum()
    calls.clear()
    with patch.object(bk, "_is_zero_adjoint", return_value=False):
        full = torch.autograd.grad(loss, (n, c), retain_graph=True)
    assert len(calls) == 160
    calls.clear()
    fast = torch.autograd.grad(loss, (n, c))
    assert len(calls) == 96
    for a, b in zip(full, fast, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    # Coupling-only path: zero state VJP must not erase a separate direct term.
    other_c = torch.tensor(0.25, dtype=n.dtype, requires_grad=True)
    other = bk._RK2Checkpoint.apply(
        n.detach(), other_c, r, prepared, None, 0.125, 0, 0, "fixed", 1.0, None
    )
    calls.clear()
    gl = torch.autograd.grad(0 * other.sum() + 3 * other_c, other_c)[0]
    assert gl.shape == torch.Size([]) and gl == 3 and not calls
