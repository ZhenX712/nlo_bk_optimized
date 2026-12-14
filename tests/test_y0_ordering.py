"""Y0 graph, full-window coverage and experimental relative-gap semantics."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from nlo_torch.spectral_refiner import BKSpectralLossResult, CrossRapiditySpectralLoss

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase4_y0_ordering import AnchoredLoss


def test_full_window_mean_reaches_violations_outside_top32():
    k = torch.linspace(2.0, 11.0, 40, dtype=torch.float64)
    scale = (0.01 / (1 + (k / 2) ** 2) ** 2).clamp_min(1e-9)
    deficit = torch.linspace(0.01, 0.4, 40, dtype=torch.float64)
    s = torch.stack((torch.ones_like(k), 1 - deficit * scale)).requires_grad_()
    y = k.new_tensor([0.0, 2.0])
    focused = CrossRapiditySpectralLoss(k, rapidities=(0, 2))(s, y)
    broad = CrossRapiditySpectralLoss(k, rapidities=(0, 2), mean_square_weight=1.0)(s, y)
    gf = torch.autograd.grad(focused.loss, s, retain_graph=True)[0]
    gb = torch.autograd.grad(broad.loss, s)[0]
    assert gf[1, 0] == 0 and gb[1, 0] < 0
    assert torch.allclose(broad.loss - focused.loss, deficit.square().mean())


def test_one_percent_gap_is_independent_of_zero_margin_ordering():
    k = torch.tensor([2.0, 4.0, 8.0], dtype=torch.float64)
    y = k.new_tensor([0.0, 2.0])
    s = torch.stack((torch.ones_like(k), torch.ones_like(k) * 1.005)).requires_grad_()
    zero = CrossRapiditySpectralLoss(k, rapidities=(0, 2), mean_square_weight=1.0)(s, y)
    gap = CrossRapiditySpectralLoss(
        k, rapidities=(0, 2), mean_square_weight=1.0, relative_gap=0.01
    )(s, y)
    assert zero.loss == 0 and gap.loss > 0
    g = torch.autograd.grad(gap.loss, s)[0]
    assert (g[0] > 0).all() and (g[1] < 0).all()
    assert torch.allclose(g[0], -1.01 * g[1])


def test_Y0_graph_and_evolution_share_one_combined_backward():
    class Counted(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.k = torch.tensor([2.0, 4.0, 8.0], dtype=torch.float64)
            self.r = torch.arange(1.0, 5.0, dtype=torch.float64)
            self.plan = object()
            self.forward_calls = self.backward_calls = 0

        def backward_hook(self, g):
            # The Y0-only graph probe can visit CatBackward with a strict-zero
            # cotangent. Count actual nonzero BK VJPs, as the solver does.
            self.backward_calls += int(bool((g != 0).any()))
            return g

        def forward(self, n):
            self.forward_calls += 1
            state = n[:3] * 0.5
            state.register_hook(self.backward_hook)
            s = torch.stack([state * (i + 1) for i in range(5)])
            z = state.square().sum()
            return BKSpectralLossResult(
                z,
                z,
                z * 2,
                s,
                n.new_tensor([2.0, 4.0, 6.0, 8.0, 10.0]),
                torch.arange(5),
                {},
                z.expand(5),
                z.expand(5),
                SimpleNamespace(N=state),
                {},
            )

    bk = Counted()
    n = torch.tensor([0.01, 0.02, 0.03, 0.04], dtype=torch.float64, requires_grad=True)
    layer = AnchoredLoss(
        bk,
        dict(active_pairs=[[0, 2], [2, 4], [0, 4]], weights={"0_2": 1.0, "2_4": 1.0, "0_4": 1.0}),
    )
    with (
        patch("phase4_y0_ordering.old.sync"),
        patch("phase4_y0_ordering.initial_filon", side_effect=lambda layer, n: 2 * n[:3]),
    ):
        out = layer(n)
    direct = torch.autograd.grad(out.full_spectra[0].sum(), n, retain_graph=True)[0]
    assert torch.equal(direct, n.new_tensor([2.0, 2.0, 2.0, 0.0]))
    out.total_loss.backward()
    assert bk.forward_calls == 1 and bk.backward_calls == 1
    assert torch.isfinite(n.grad).all() and n.grad.norm() > 0
