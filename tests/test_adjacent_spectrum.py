"""The experimental adjacent interface must not change production Filon or the formal gate."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from nlo_torch.numerics.momentum_differentiable import (
    fourier_bessel_differentiable,
    make_filon_plan,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from adjacent_spectrum import denominator, filon_adjacent, verdict
from numerical_inputs import SITES, D, inputs


def test_filon_adjacent_values_shapes_and_vjp():
    r = torch.logspace(-5, 1, 34, dtype=torch.float64)
    k = torch.tensor(
        [0.2, 1.0, 1.001, 7.18621, 7.19449, 62.66138647, 62.73356960, 100.0], dtype=r.dtype
    )
    plan = make_filon_plan(r, k, panels=96, spline_degree=5)
    n = (-torch.expm1(-(r**1.6) / 3)).requires_grad_()
    j = torch.tensor([1, 3, 5])
    a = filon_adjacent(plan, n, j)
    b = fourier_bessel_differentiable(r, n, k, plan=plan).diff()[j]
    torch.testing.assert_close(a, b, rtol=1e-10, atol=4e-14)
    assert torch.equal(a, filon_adjacent(plan, n.repeat(13, 1), j)[4])
    for i in range(3):
        first = torch.autograd.grad(a[i], n, retain_graph=True)[0]
        second = torch.autograd.grad(b[i], n, retain_graph=True)[0]
        torch.testing.assert_close(first, second, rtol=1e-8, atol=2e-12)
    with pytest.raises(IndexError):
        filon_adjacent(plan, n, [-1])


def test_mpfr_nodes_and_quintic():
    g = pytest.importorskip("gmpy2")
    from numerical_mp import legendre, quintic

    with g.context(precision=128):
        nodes = legendre(24)
        for d in (0, 1, 4, 42, 46, 47):
            expected = g.mpfr(2) / (d + 1) if d % 2 == 0 else 0
            assert abs(sum(w * x**d for x, w in nodes) - expected) < g.mpfr("1e-34")
        r = [g.exp(g.mpfr(i) / 3) for i in range(-10, 24)]
        n = [g.exp(-20 + g.log(x) - g.log(x) ** 4 / 10000) for x in r]
        keys, coeff, upper = quintic(r, n)
        assert upper < 0
        for x, p in zip(keys, coeff[:-1], strict=True):
            h = g.mpfr("0.17")
            assert abs(
                sum(v * h**i for i, v in enumerate(p)) - (-20 + x + h - (x + h) ** 4 / 10000)
            ) < g.mpfr("1e-31")


def test_full_mp_convergence_separate_from_term_reduction():
    pytest.importorskip("gmpy2")
    from numerical_local import classify

    results = [
        json.loads((D / f"mp_{order}_{bits}.json").read_text())["data"]
        for order, bits in [(24, 80), (24, 128), (40, 256), (64, 256)]
    ]
    for j in map(str, SITES):
        data = [item[j]["states"]["step_36"]["delta"] for item in results]
        checked = classify(data, results[-1][j]["den"])
        assert checked["status"] == "decreasing" and float(checked["error"]) < 1e-19
    bad = results[-1]["5713"]["states"]["reject_34_00"]
    assert float(bad["residual"]) > 0
    row = json.loads((D / "screen_40.json").read_text())["details"]["reject_36_01"]["7595"]
    assert float(row["term_sum_256"]) == row["fsum"] and row["fsum"] > 0
    assert float(results[-1]["7595"]["states"]["reject_36_01"]["residual"]) < 0


def test_gauss_batch_shape_and_direct_adjacent():
    pytest.importorskip("gmpy2")
    from adjacent_spectrum import factors, gauss_adjacent
    from numerical_mp import quadrature

    r, k, n = inputs()
    j = 7595
    one = factors(quadrature, r, n[3], k[-1], 24)
    many = factors(quadrature, r, n, k[-1], 24)
    a, b = gauss_adjacent(one, k, j), gauss_adjacent(many, k, j, 3)
    assert a["term_sum_256"] == b["term_sum_256"]
    assert abs(a["compensated"] - a["fsum"]) < 1e-17
    assert abs(a["pairwise"] - a["fsum"]) < 2e-17
    direct = quadrature.gauss_spectra(r, np.log(n[3]), k[[j, j + 1, -1]], order=24)
    assert abs(np.diff(direct)[0] - a["fsum"]) < 2e-16
    assert a["cancellation"] > 1e13


def test_unresolved_is_not_pass_and_margin_is_nonzero():
    d = denominator(np.array([62.66138647, 62.73356960]))[0]
    assert verdict(-1e-4 * d, 1e-18, d) == "numerically unresolved"
    assert verdict(-1.1e-4 * d, 1e-18, d) == "decreasing"
    assert verdict(-0.9e-4 * d, 1e-18, d) == "violation"
    assert verdict(-1.1e-4 * d, 1e-13, d) == "numerically unresolved"
    with pytest.raises(ValueError):
        verdict(np.nan, 1e-15, d)


def test_integer_accumulation_including_subnormals(tmp_path):
    import shutil

    if not shutil.which("g++"):
        pytest.skip("diagnostic integer reduction requires g++")
    from numerical_accumulate import build

    func = build(tmp_path / "probe.so")
    x = np.array([1e25, 1.0, 1e-26, -1.0, -1e25, -1e-26, -np.nextafter(0.0, 1.0)])
    bins = np.zeros(68, dtype=np.uint32)
    result = np.zeros(1)
    for sign in (1, -1):
        assert func(len(x), x, np.full_like(x, sign), result, bins) == 0
        assert int.from_bytes(bins.astype("<u4").tobytes(), "little", signed=True) == -sign


def test_exact_limb_archives_match_local_high_precision_sums():
    for order in (24, 40):
        a = np.load(D / f"exact_{order}.npz")
        assert a["exact"].shape == (13, 8001)
        for root in [D, D / "extended"]:
            b = json.loads((root / f"screen_{order}.json").read_text())["details"]
            for i, name in enumerate(a["names"]):
                for j, row in b[name].items():
                    assert a["exact"][i, int(j)] == float(row["term_sum_256"])
