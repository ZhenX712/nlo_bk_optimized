"""The public loss must preserve the native trainable coupling path."""

from dataclasses import replace

import pytest
import torch

from nlo_torch.bk.config import BKConfig
from nlo_torch.numerics.momentum_differentiable import make_filon_plan
from nlo_torch.spectral_refiner import DifferentiableBKSpectralLoss


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Actual CUDA VJP required")
def test_live_coupling_public_loss_cache_replay_and_fresh_grid(tmp_path):
    r = torch.logspace(-6, 3, 17, device="cuda", dtype=torch.float64)
    k = torch.logspace(-2, 1, 19, device=r.device, dtype=r.dtype)
    plan = make_filon_plan(r[:-1], k, rmax=850, panels=128)
    config = replace(
        BKConfig(), MCINTPOINTS=32, SHARED_TRAIN_POINTS=32, SHARED_TRAIN_ROUNDS=0, RPOINTS=16
    )
    layer = DifferentiableBKSpectralLoss(
        r,
        k,
        config,
        plan=plan,
        target_rapidities=(0.2,),
        cache_dir=tmp_path,
        backward_mode="stage_cache",
    )
    n = torch.sigmoid(-2 + 0.4 * r.log()).requires_grad_()
    logc = r.new_tensor(config.C2).log().requires_grad_()
    a = layer(n, log_c2=logc)
    ga = torch.autograd.grad(a.total_loss, (n, logc))
    layer.backward_mode = "checkpoint"
    b = layer(n, log_c2=logc, replay=a.flow.replay)
    gb = torch.autograd.grad(b.total_loss, (n, logc))
    torch.testing.assert_close(a.spectra, b.spectra, rtol=0, atol=0)
    for x, y in zip(ga, gb, strict=True):
        assert torch.isfinite(x).all() and x.norm() > 0
        torch.testing.assert_close(x, y, rtol=1e-10, atol=1e-10)
    assert layer._api.last_coupling_binding["explicit_replay"]
    with pytest.raises(ValueError, match="either"):
        layer(n, C2=config.C2, log_c2=logc)
    changed = logc.detach() + 0.02
    with torch.no_grad():
        c = layer(n.detach(), log_c2=changed)
        fixed = layer(n.detach(), C2=float(changed.exp()))
    assert c.flow.replay is not a.flow.replay
    assert c.flow.replay.epochs[0].prepared is not a.flow.replay.epochs[0].prepared
    assert c.flow.replay.adaptation_c2 == float(changed.exp())
    assert c.flow.evaluated_c2 == c.flow.replay.adaptation_c2
    torch.testing.assert_close(c.spectra, fixed.spectra, rtol=0, atol=0)
