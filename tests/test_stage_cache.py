"""Actual CUDA cache/checkpoint parity and accepted/rejected graph lifetime."""

import gc
import math
import sys
import weakref
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from nlo_torch.bk import differentiable as bk
from nlo_torch.bk.config import BKConfig
from nlo_torch.spectral_refiner.api import fp64_sampling_scope, rapidity_indices

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from zero_adjoint_diagnostics import reverse_counts


@pytest.fixture(scope="module")
def flows():
    if not torch.cuda.is_available():
        pytest.skip("Actual CUDA BK required")
    torch.manual_seed(13)
    r = torch.logspace(-6, 3, 17, device="cuda", dtype=torch.float64)
    net = torch.nn.Sequential(
        torch.nn.Linear(1, 3, device=r.device, dtype=r.dtype),
        torch.nn.Tanh(),
        torch.nn.Linear(3, 1, device=r.device, dtype=r.dtype),
    )
    n = torch.sigmoid(-2 + 0.4 * r.log() + 0.001 * net(r.log()[:, None]).flatten())
    logc = r.new_tensor(math.log(0.77971565338098747), requires_grad=True)
    cfg = replace(
        BKConfig(),
        NF=4,
        ACTIVE_NF=True,
        C2=0.77971565338098747,
        RPOINTS=16,
        MCINTPOINTS=32,
        SHARED_TRAIN_POINTS=32,
        SHARED_TRAIN_ROUNDS=0,
    )
    with fp64_sampling_scope():
        full = bk.solve_bk_differentiable(r, n, cfg, 10.0, 7, method="adaptive", log_c2=logc)
        cached = bk.solve_bk_differentiable(
            r, n, cfg, 10.0, 7, method="adaptive", log_c2=logc, backward_mode="stage_cache"
        )
    return r, n, logc, net, cfg, full, cached


def test_fresh_and_replay_forward_with_trainable_coupling(flows):
    r, n, logc, net, cfg, full, cached = flows
    torch.testing.assert_close(full.N, cached.N, rtol=0, atol=0)
    assert full.replay.metadata() == cached.replay.metadata()
    with fp64_sampling_scope():
        replay = bk.solve_bk_differentiable(
            r, n, cfg, 10.0, 7, replay=full.replay, log_c2=logc, backward_mode="stage_cache"
        )
    torch.testing.assert_close(replay.N, cached.N, rtol=0, atol=0)
    loss = replay.N[-1].sum()
    with reverse_counts(True) as count:
        gradients = torch.autograd.grad(loss, (n, logc, *net.parameters()), retain_graph=True)
    assert count["rhs_recomputations"] == count["k1_forward"] == count["shared_forward"] == 0
    assert count["k1_vjp"] == count["shared_k2_kf_vjp"] == 4 * len(full.replay.steps)
    assert all(torch.isfinite(g).all() for g in gradients)


@pytest.mark.parametrize("targets", [(2.0,), (10.0,), (2.0, 4.0, 6.0, 8.0, 10.0), ()])
def test_cached_vjp_all_parameters_and_zero_skip(flows, targets):
    r, n, logc, net, cfg, full, cached = flows
    checkpoint = full
    seed = torch.zeros_like(full.N)
    for i in rapidity_indices(full.y, targets).tolist():
        seed[i] = torch.linspace(0.1, 1.0, len(r), device=r.device, dtype=r.dtype)
    variables = (n, logc, *net.parameters())
    with reverse_counts(True) as a:
        reference = torch.autograd.grad((checkpoint.N * seed).sum(), variables, retain_graph=True)
    with reverse_counts(True) as b:
        result = torch.autograd.grad((cached.N * seed).sum(), variables, retain_graph=True)
    for x, y in zip(reference, result, strict=True):
        # NF4 repeat-vs-repeat native atomic variation is measured separately;
        # the original production gradient gate and zero predicate are unchanged.
        torch.testing.assert_close(x, y, atol=1e-11, rtol=1e-11)
        assert torch.isfinite(y).all()
    assert a["executed"] == b["executed"] and a["skipped"] == b["skipped"]
    assert b["rhs_recomputations"] == b["k1_forward"] == b["shared_forward"] == 0
    assert a["k1_vjp"] == b["k1_vjp"] == b["shared_k2_kf_vjp"] == 4 * b["executed"]
    if targets:
        assert all(g.norm() > 0 for g in result[2:])
    else:
        assert b["executed"] == 0 and all(bool((g == 0).all()) for g in result)


@pytest.mark.parametrize("zero_seed", [True, False])
def test_rejected_error_and_accepted_graphs_are_released(zero_seed):
    if not torch.cuda.is_available():
        pytest.skip("Actual CUDA BK required")
    r = torch.logspace(-6, 3, 17, device="cuda", dtype=torch.float64)
    n = torch.sigmoid(-2 + 0.4 * r.log()).requires_grad_()
    cfg = replace(
        BKConfig(), RPOINTS=16, MCINTPOINTS=32, SHARED_TRAIN_POINTS=32, SHARED_TRAIN_ROUNDS=0
    )
    trials, refs, flags = [], [], []
    current = [-1]
    original_trial, original_rhs = bk._stage_cache_trial, bk.derivative_components

    class Packed:
        def __init__(self, tensor):
            self.tensor = tensor.detach()  # Do not introduce hook reference cycles.

    def pack(t):
        obj = Packed(t)
        refs.append((current[0], weakref.ref(obj)))
        return obj

    def trial(*a, **kw):
        current[0] += 1
        trials.append(current[0])
        return original_trial(*a, **kw)

    def rhs(*a, **kw):
        flags.append(torch.is_grad_enabled())
        return original_rhs(*a, **kw)

    with (
        patch.object(bk, "_stage_cache_trial", trial),
        patch.object(bk, "derivative_components", rhs),
    ):
        with (
            torch.autograd.graph.saved_tensors_hooks(pack, lambda p: p.tensor),
            fp64_sampling_scope(),
        ):
            flow = bk.solve_bk_differentiable(
                r, n, cfg, 0.4, 7, method="adaptive", backward_mode="stage_cache"
            )
    gc.collect()
    live = {i for i, ref in refs if i >= 0 and ref() is not None}
    assert flow.replay.rejected > 0
    assert len(trials) == len(flow.replay.steps) + flow.replay.rejected
    assert len(live) == len(flow.replay.steps)  # All rejected local graphs freed.
    assert flags == [True, False, True, True, True] * len(trials)
    # Both a skipped and an evaluated reverse must release all accepted graphs.
    with reverse_counts(True) as counts:
        gradient = torch.autograd.grad((0 if zero_seed else 1) * flow.N.sum(), n)[0]
    assert torch.isfinite(gradient).all()
    if zero_seed:
        assert bool((gradient == 0).all()) and counts["executed"] == 0
    else:
        assert gradient.norm() > 0 and counts["executed"] == len(flow.replay.steps)
    gc.collect()
    assert not any(ref() is not None for _, ref in refs)


def test_fixed_step_cache_and_coupling_only_cpu_unit(monkeypatch):
    """Deterministic toy RHS, not physical CUDA validation."""
    calls = []

    def rhs(r, n, config, prepared, *, log_c2, **kw):
        calls.append(1)
        return None, None, None, 2 * n + log_c2

    monkeypatch.setattr(bk, "derivative_components", rhs)
    n = torch.arange(1.0, 4.0, dtype=torch.float64)
    c = n.new_tensor(0.25, requires_grad=True)
    payload = bk._stage_cache_step(
        n, c, lambda a, coupling: bk.rk2_step(a, 0.125, lambda v: 2 * v + coupling)
    )
    y = bk._RK2StageCache.apply(n, c, payload)
    first = torch.autograd.grad(y.sum(), c, retain_graph=True)[0]
    second = torch.autograd.grad(y.sum(), c)[0]
    torch.testing.assert_close(first, second, atol=0, rtol=0)
    assert first == 0.421875 and not calls
