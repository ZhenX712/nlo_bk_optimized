"""Selected-slice training protocol through the actual CUDA discrete adjoint."""

from dataclasses import replace

import pytest
import torch

from nlo_torch.bk.config import BKConfig
from nlo_torch.spectral_refiner import DifferentiableBKSpectralLoss
from nlo_torch.spectral_refiner.api import rapidity_indices


def test_target_indices_do_not_round_to_a_nearby_slice():
    y = torch.arange(51, dtype=torch.float64) * 0.2
    assert rapidity_indices(y, (2, 4, 6, 8, 10)).tolist() == [10, 20, 30, 40, 50]
    with pytest.raises(ValueError, match="absent"):
        rapidity_indices(y, (2.01,))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real CUDA BK required")
def test_one_flow_selected_filon_one_combined_adjoint(tmp_path, monkeypatch):
    import nlo_torch.bk.differentiable as bk
    from nlo_torch.numerics.momentum_differentiable import make_filon_plan
    from nlo_torch.spectral_refiner.backend import PlanObjective, objective
    from nlo_torch.spectral_refiner.objectives import focused, residuals

    r = torch.logspace(-6, 3, 31, dtype=torch.float64, device="cuda")
    k = torch.logspace(-2, 2, 31, dtype=r.dtype, device=r.device)
    plan = make_filon_plan(r[:-1], k, rmax=850, panels=128)
    config = replace(
        BKConfig(), RPOINTS=30, MCINTPOINTS=32, SHARED_TRAIN_POINTS=32, SHARED_TRAIN_ROUNDS=0
    )
    layer = DifferentiableBKSpectralLoss(
        r, k, config, plan=plan, target_rapidities=(0.2, 0.4), cache_dir=tmp_path
    )
    calls = dict(forward=0, filon=[], backward=0)
    original_forward, original_spectra = bk.solve_bk_differentiable, PlanObjective.spectra
    original_backward = bk._RK2Checkpoint.backward

    def forward(*a, **kw):
        calls["forward"] += 1
        return original_forward(*a, **kw)

    def spectra(self, n):
        calls["filon"].append(tuple(n.shape))
        return original_spectra(self, n)

    def backward(*a, **kw):
        calls["backward"] += 1
        return original_backward(*a, **kw)

    monkeypatch.setattr(bk, "solve_bk_differentiable", forward)
    monkeypatch.setattr(PlanObjective, "spectra", spectra)
    monkeypatch.setattr(bk._RK2Checkpoint, "backward", staticmethod(backward))
    torch.manual_seed(7)
    net = torch.nn.Sequential(
        torch.nn.Linear(1, 4, device=r.device, dtype=r.dtype),
        torch.nn.Tanh(),
        torch.nn.Linear(4, 1, device=r.device, dtype=r.dtype),
    )
    n = torch.sigmoid(-2 + 0.4 * r.log() + net(r.log()[:, None]).flatten() * 0.001)
    old_dtype = torch.get_default_dtype()
    result = layer(n)
    assert torch.get_default_dtype() == old_dtype
    assert result.indices.tolist() == [1, 2]
    assert result.flow.replay.method == "adaptive"
    assert result.flow.replay.config.DE_SOLVER_STEP == 0.2
    assert calls["forward"] == 1 and calls["filon"] == [(2, 31)]
    pos, mono = residuals(result.spectra, k)
    p, m = [torch.stack([focused(row) for row in v]) for v in (pos, mono)]
    torch.testing.assert_close(result.total_loss, p.sum() + p.max() + m.sum() + m.max())
    assert result.total_loss > 0
    result.total_loss.backward()
    assert calls["forward"] == 1
    assert calls["backward"] == len(result.flow.replay.steps)
    for param in net.parameters():
        assert param.grad.dtype == torch.float64 and torch.isfinite(param.grad).all()
        assert param.grad.norm() > 0
    with torch.no_grad():
        full = original_spectra(objective(layer._api), result.flow.N)
    torch.testing.assert_close(result.spectra.detach(), full[result.indices], rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="FP64"):
        layer(n.float())
