"""Objective and public-interface regressions independent of historical optimization."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from nlo_torch.bk.config import BKConfig
from nlo_torch.spectral_refiner import RefinerConfig, SpectralRefiner, load_initial_state
from nlo_torch.spectral_refiner.objectives import (
    classify_spectra,
    residuals,
    restoration_terms,
    slope_anomaly,
    smoothness_evidence,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from multi_rapidity import terms
from verify_multi_rapidity import cpu_objective


def test_exact_original_objective_and_all_adjacencies():
    k = torch.logspace(-2, 2, 35, dtype=torch.float64)
    s = (0.01 / (1 + (k / 2) ** 2) ** 2).repeat(4, 1).requires_grad_()
    o = cpu_objective(k, dict(constraints=dict(positive_floor=1e-12, monotonicity_margin=1e-4)))
    s = s - 1e-6
    j, _ = restoration_terms(s, k, objective="positivity")
    old = terms(s, o)[1]
    assert torch.equal(j, old)
    assert torch.equal(
        torch.autograd.grad(j, s, retain_graph=True)[0], torch.autograd.grad(old, s)[0]
    )
    _, r = residuals(s, k)
    assert r.shape == (4, 34)


def test_positive_rising_flat_target_is_strict_and_no_log_of_negative():
    k = torch.logspace(-2, 1, 33, dtype=torch.float64)
    s = torch.ones((2, 33), dtype=k.dtype, requires_grad=True)
    v, r = restoration_terms(s, k)
    assert r["objective"] == "strict" and v > 0
    assert torch.isfinite(torch.autograd.grad(v, s)[0]).all()
    n = torch.tensor([[-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0]], dtype=k.dtype, requires_grad=True)
    high, valid = slope_anomaly(n, torch.arange(1, 8, dtype=k.dtype))
    assert not valid[0, 0] and torch.isfinite(torch.autograd.grad(high.sum(), n)[0]).all()


def test_smooth_curvature_has_no_high_frequency_penalty():
    x = torch.linspace(-2.0, 2.0, 101, dtype=torch.float64)
    # log S cubic gives a quadratic effective slope, which is permitted.
    s = (-3 - 2 * x - 0.08 * x**2 - 0.01 * x**3).exp()[None]
    high, valid = slope_anomaly(s, x.exp())
    assert valid.all() and high.abs().max() < 1e-11
    copies = s.repeat(4, 1, 1)
    e = smoothness_evidence(
        copies, x.exp(), radial_converged=None, rapidity_converged=None, integration_resolved=None
    )
    assert not e["support"].any()
    with pytest.raises(ValueError, match="confirmed"):
        restoration_terms(s, x.exp(), objective="smoothness")


def test_smoothness_vjp_only_certified_positive_support():
    k = torch.logspace(-2, 2, 61, dtype=torch.float64)
    s = (k.pow(-2) * (1 + 0.002 * torch.cos(torch.arange(61) * 2.0))).repeat(2, 1).requires_grad_()
    v, valid = slope_anomaly(s, k)
    support = torch.ones_like(valid)
    loss, _ = restoration_terms(
        s, k, objective="smoothness", smooth_support=support, smooth_floor=torch.full_like(v, 1e-6)
    )
    grad = torch.autograd.grad(loss, s)[0]
    d = s.detach() * 0.01 * torch.cos(k)[None]
    eps = 1e-5

    def f(n):
        return restoration_terms(
            n,
            k,
            objective="smoothness",
            smooth_support=support,
            smooth_floor=torch.full_like(v, 1e-6),
        )[0]

    fd = (f(s.detach() + eps * d) - f(s.detach() - eps * d)) / (2 * eps)
    torch.testing.assert_close(fd, (grad * d).sum(), rtol=1e-5, atol=1e-6)


def test_independent_configuration_disagreement_is_uncertain():
    k = torch.logspace(-2, 2, 21, dtype=torch.float64)
    s = torch.ones((4, 2, 21), dtype=k.dtype)
    s[0, 1, 7] = -1
    decision = classify_spectra(s, k)
    assert decision["positivity"]["uncertain"][1, 7]
    assert not decision["positivity"]["restore"][1, 7]
    spectrum = s[0].clone().requires_grad_()
    loss, _ = restoration_terms(
        spectrum,
        k,
        objective="positivity",
        positivity_support=decision["positivity"]["restore"],
    )
    assert loss == 0
    assert not torch.autograd.grad(loss, spectrum)[0].any()


def test_input_formats_and_no_gradient_disconnection(tmp_path):
    r = torch.logspace(-6, 3, 31, dtype=torch.float64)
    k = torch.logspace(-2, 2, 11, dtype=r.dtype)
    n = torch.sigmoid(r.log())
    np.savez(tmp_path / "a.npz", r=r, N0=n, k=k, C2=0.7)
    np.savetxt(
        tmp_path / "a.csv", np.column_stack((r, n)), delimiter=",", header="r,N0", comments=""
    )
    torch.save(dict(r=r, N0=n, k=k, C2=0.7), tmp_path / "a.pt")
    for name in ("a.npz", "a.csv", "a.pt"):
        q = load_initial_state(tmp_path / name, k=k, device="cpu")
        assert torch.equal(q["N0"], n) and torch.equal(q["r"], r)
    cfg = RefinerConfig(tmp_path, {}, BKConfig(), updates=0)
    api = SpectralRefiner(r, k, cfg)
    api._validate(n.requires_grad_())
    with pytest.raises(ValueError):
        api._validate(n.float())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for actual BK")
def test_public_tensor_path_reaches_every_network_parameter(tmp_path):
    from nlo_torch.numerics.momentum_differentiable import make_filon_plan

    device = "cuda"
    r = torch.logspace(-6, 3, 31, device=device, dtype=torch.float64)
    k = torch.logspace(-2, 1, 7, device=device, dtype=r.dtype)
    model = torch.nn.Sequential(torch.nn.Linear(1, 4), torch.nn.Tanh(), torch.nn.Linear(4, 1)).to(
        device=device, dtype=r.dtype
    )
    perturb = model(r.log()[:, None]).squeeze() * 1e-3
    n = torch.sigmoid(-2 + 0.4 * r.log() + perturb)
    plan = make_filon_plan(r[:-1], k, rmax=850.0, panels=128)
    cfg = RefinerConfig(
        tmp_path,
        dict(constraints=dict(positive_floor=1e-12, monotonicity_margin=1e-4)),
        replace(BKConfig(), RPOINTS=30, SHARED_TRAIN_POINTS=32, SHARED_TRAIN_ROUNDS=0),
        maxy=0.2,
        updates=0,
    )
    api = SpectralRefiner(r, k, cfg, plan=plan)
    from nlo_torch.spectral_refiner.api import fp64_sampling_scope

    previous = torch.get_default_dtype()
    f, s = api.evaluate(n, samples=32)
    assert torch.get_default_dtype() == previous
    assert f.replay.method == "adaptive"
    from nlo_torch.bk.differentiable import solve_bk_differentiable

    with fp64_sampling_scope(), torch.no_grad():
        reference = solve_bk_differentiable(
            r, n.detach(), replace(cfg.bk, MCINTPOINTS=32), cfg.maxy, 7, method="adaptive"
        )
    torch.testing.assert_close(f.N.detach(), reference.N, rtol=0, atol=1e-12)
    with fp64_sampling_scope():
        points = torch.quasirandom.SobolEngine(6, scramble=True, seed=7).draw(
            32, dtype=torch.float64
        )
    assert torch.equal(next(iter(f.replay.epochs.values())).points.cpu(), points)
    loss = (s[-1] * torch.linspace(0.1, 1.0, len(k), device=device, dtype=r.dtype)).sum()
    loss.backward()
    for p in model.parameters():
        assert (
            p.grad is not None
            and p.grad.dtype == torch.float64
            and torch.isfinite(p.grad).all()
            and bool((p.grad != 0).any())
        )


def test_mp_clipping_roots_preserve_exact_saturation():
    g = pytest.importorskip("gmpy2")
    from numerical_mp import polynomial_roots, shape

    with g.context(precision=128):
        expected = [g.mpfr(i) / 10 for i in range(1, 6)]
        p = [g.mpfr(1)]
        for root in expected:
            q = [g.mpfr(0)] * (len(p) + 1)
            for i, c in enumerate(p):
                q[i] -= root * c
                q[i + 1] += c
            p = q
        actual = polynomial_roots(p, g.mpfr(0), g.mpfr(1))
        assert len(actual) == 5
        assert max(abs(a - b) for a, b in zip(actual, expected)) < g.mpfr("1e-32")
        assert shape(g.mpfr(".2"), [g.mpfr(1), *([g.mpfr(0)] * 5)]) == 0


def test_cached_forward_cannot_be_reused_for_changed_input(tmp_path):
    from nlo_torch.spectral_refiner.backend import bind_experiment

    r = torch.logspace(-6, 3, 31, dtype=torch.float64)
    k = torch.logspace(-2, 2, 11, dtype=r.dtype)
    n = torch.sigmoid(r.log())
    cfg = RefinerConfig(tmp_path, {}, BKConfig(), updates=0)
    api = SpectralRefiner(r, k, cfg)
    bind_experiment(api, n, tmp_path)
    bind_experiment(api, n.clone(), tmp_path)
    before = (tmp_path / "input_binding.json").read_bytes()
    changed = n.clone()
    changed[10] += 1e-9
    with pytest.raises(ValueError, match="bound"):
        bind_experiment(api, changed, tmp_path)
    with pytest.raises(ValueError, match="bound"):
        bind_experiment(
            SpectralRefiner(r, k, replace(cfg, bk=replace(cfg.bk, C2=0.9))), n, tmp_path
        )
    assert (tmp_path / "input_binding.json").read_bytes() == before


def test_resume_does_not_promote_numerically_excluded_intervals(tmp_path):
    from nlo_torch.spectral_refiner.backend import restored_support

    raw = np.array([[False, True, True]])
    approved = np.array([[False, True, False]])
    np.savez(
        tmp_path / "classification.npz",
        strict_restore=raw,
        strict_approved=approved,
        positivity_restore=np.zeros((1, 4), dtype=bool),
    )
    with np.load(tmp_path / "classification.npz") as saved:
        selected, _ = restored_support(saved, reviewed=True)
        assert np.array_equal(selected, approved)
    with pytest.raises(ValueError, match="reviewed support"):
        restored_support(dict(strict_restore=raw, positivity_restore=raw), reviewed=True)


def test_formal_gamma_cap_cannot_be_relaxed_by_input_config(tmp_path):
    import copy

    from physical_amplitude import H, pt, read

    source = H / "physical_input.pt"
    if not source.exists():
        pytest.skip("Requires archived formal grid")
    data = pt(source)
    physics = copy.deepcopy(read(H / "input_provenance.json")["formal_config"])
    physics["physics"]["gamma_max"] = 1.0
    cfg = RefinerConfig(tmp_path, physics, BKConfig(), updates=0)
    with pytest.raises(ValueError, match="unchanged formal physics"):
        SpectralRefiner(data["r"], data["k"], cfg).refine(data["N0"])
    assert not (tmp_path / "start").exists()
    assert len(list((tmp_path / "failures").glob("*.json"))) == 1


def test_new_solver_wrappers_cannot_use_implicit_rk_protocol():
    import ast

    root = Path(__file__).resolve().parents[1]
    files = [root / "src/nlo_torch/spectral_refiner/api.py", *root.glob("scripts/refiner_*.py")]
    for file in files:
        for node in ast.walk(ast.parse(file.read_text())):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "solve_bk_differentiable"
            ):
                assert {"method", "replay"} & {k.arg for k in node.keywords}, (file, node.lineno)
