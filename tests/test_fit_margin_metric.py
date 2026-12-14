"""Check the full SPD amplitude metric used only by the cheap optimizer."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase4_fit_margin import Metric


def test_inverse_root_matches_dense_spd_metric_with_null_directions():
    generator = torch.Generator().manual_seed(19)
    j = torch.randn(5, 11, generator=generator, dtype=torch.float64)
    _, singular, v = torch.linalg.svd(j, full_matrices=False)
    metric = object.__new__(Metric)
    metric.v, metric.lam = v, 0.02
    metric.factor = ((singular.square() + metric.lam) / metric.lam).rsqrt() - 1
    eye = torch.eye(11, dtype=torch.float64)
    w = metric.inverse_root(eye)
    h = j.T @ j + metric.lam * eye
    torch.testing.assert_close(w @ h @ w, eye, rtol=1e-11, atol=1e-11)
    g = torch.randn(11, generator=generator, dtype=torch.float64)
    torch.testing.assert_close(
        metric.inverse_root(metric.inverse_root(g)),
        torch.linalg.solve(h, g),
        rtol=1e-11,
        atol=1e-11,
    )


def test_network_metric_is_identity():
    metric = object.__new__(Metric)
    metric.v = None
    x = torch.arange(12, dtype=torch.float64).reshape(3, 4)
    assert torch.equal(metric.inverse_root(x), x)
