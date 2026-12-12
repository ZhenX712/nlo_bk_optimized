"""Small FP64 regressions independent of saved CUDA replay files."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np
import pytest
import torch
from multi_rapidity import base, focus, terms
from multi_rapidity_search import Coordinates, changed_support, coordinate_scale, policy
from verify_multi_rapidity import cpu_objective


def sample():
    k = torch.logspace(-2, 2, 41, dtype=torch.float64)
    config = {"constraints": {"monotonicity_margin": 1.0e-4, "positive_floor": 1.0e-10}}
    return cpu_objective(k, config)


def test_joint_not_diluted_and_worst_switches():
    o = sample()
    signed = torch.full((16, 41), -1.0, dtype=torch.float64)
    signed[10, 5] = 1
    signed[11, 7] = 2
    s = 1e-10 - signed * o.scale
    per, total, slopes, pos = terms(s, o)
    torch.testing.assert_close(pos, signed)
    assert int(per.argmax()) == 11 and slopes.shape == (16, 40)
    assert float(total) == pytest.approx(9 * (1 + 1 / 32))
    s[10, 9] = 1e-10 - 3 * o.scale[9]
    assert int(terms(s, o)[0].argmax()) == 10
    assert focus(slopes[0]) == 0


@pytest.mark.parametrize("metric", ["A", "B", "C"])
def test_coordinate_derivative_and_boundaries(metric):
    n = torch.tensor([1e-14, 1e-11, 0.03, 0.4, 1 - 1e-13, 1.0], dtype=torch.float64)
    model = base.FullGridLogits(n)
    with torch.no_grad():
        model.logits[2] = 0.04
    jac = torch.autograd.grad(model().sum(), model.logits)[0]
    scale = coordinate_scale(jac, model().detach(), model.active, metric, 0.005)
    coords = Coordinates(model, scale)
    assert torch.equal(coords(), model()) and torch.isfinite(scale).all()
    diag = torch.autograd.grad(coords().sum(), coords.logits)[0]
    torch.testing.assert_close(diag, jac * scale)
    a = model.active
    if metric != "A":
        weight = jac[a] if metric == "B" else jac[a] / model().detach()[a]
        torch.testing.assert_close(scale[a].reciprocal().square(), weight.square() + 0.005**2)
    with torch.no_grad():
        coords.logits.fill_(0.0001)
    assert torch.equal(coords()[~a], n[~a])


def test_slice_edge_matches_full_vjp_and_has_no_future_contribution():
    o = sample()
    x = torch.linspace(1.0, 3.0, 41, dtype=torch.float64, requires_grad=True)
    states = [x]
    for _ in range(4):
        states.append(states[-1] + 0.02 * states[-1].square())
    y = torch.stack(states)
    s = 1e-10 - y * o.scale
    L = terms(s, o)[0][2]
    direct = torch.autograd.grad(L, y, retain_graph=True)[0]
    edge = torch.autograd.graph.GradientEdge(*y.grad_fn.next_functions[2])
    v = torch.autograd.grad(edge, x, direct[2], retain_graph=True)[0]
    torch.testing.assert_close(v, torch.autograd.grad(L, x)[0])


def test_shifted_violations_rejected_even_when_count_unchanged(tmp_path):
    o = sample()
    paths = [tmp_path / "a", tmp_path / "b"]
    for j, p in enumerate(paths):
        p.mkdir()
        s = o.scale.expand(16, -1).clone()
        s[9, 10 + j] = -1.0
        s[1, 21 + j] = 1.0
        np.savez(p / "state.npz", spectrum=s)
    changes = changed_support(*paths, "Filon", o)
    assert changes["new_floor_failures"] == [[9, 11]]
    assert [1, 21] in changes["new_early_failures"]


def test_joint_gain_does_not_waive_slice_protection():
    def record(x):
        return dict(
            joint=x,
            focused=x,
            maximum=x,
            worst=dict(minimum=-x),
            integral_logk=x,
            negative_points=5,
            by_y=[
                dict(
                    y=y,
                    below_floor=int(y == 2),
                    negative_points=1,
                    minimum=-x,
                    maximum=x,
                    positivity=x,
                    integral_logk=x,
                    width=x,
                    shape=x,
                    slope_max=x,
                    strict_decrease_violations=int(y == 0.2),
                    rising_intervals=1,
                    flat=0,
                )
                for y in [0.2, 0.4, 1.8, 2.0]
            ],
        )

    a, b = record(0.5), record(0.4)
    assert not policy(a, b)[0]
    b["by_y"][2]["below_floor"] = 1
    b["by_y"][0]["shape"] = 0.6
    b["by_y"][1]["strict_decrease_violations"] = 1
    b["by_y"][3]["maximum"] = 0.51
    assert len(policy(a, b)[0]) == 4


def test_sparse_guard_only_at_crossing_or_shrinking_margin():
    from multi_guards import required

    def slices(values):
        return dict(
            by_y=[
                dict(positive_residual_max=v, below_floor=int(v > 0), slope_max=-1) for v in values
            ]
        )

    a = slices([-0.5, -0.01, 0.02, -0.02, -0.05, -0.06])
    b = slices([-0.4, -0.015, -0.001, -0.01, -0.04, 0.01])
    assert required(a, b) == [(2, "positive"), (3, "positive")]
