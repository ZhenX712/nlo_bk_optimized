import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np
import pytest
import torch
from constrained_initial_state_optimization import (
    POLICY,
    InitialConstraints,
    primary_improves,
    project_qp,
    strict_slope_residuals,
)


def test_projected_qp_preserves_full_dimension_and_halfspace():
    pytest.importorskip("quadprog")
    d = np.zeros(566)
    d[0] = 0.6
    d[1] = -0.8
    A = np.zeros((1, 566))
    A[0, 0] = 1
    p, info = project_qp(d, A, np.array([0.0]), 1.0)
    assert p.shape == (566,) and info["dimension"] == 566
    np.testing.assert_allclose(p, np.r_[0.0, -0.8, np.zeros(564)], atol=1e-9)


def test_infeasible_qp_is_reported_without_relaxation():
    pytest.importorskip("quadprog")
    with pytest.raises(RuntimeError, match="infeasible|Infeasible"):
        project_qp(
            np.array([0.2, 0.0]), np.array([[1.0, 0.0], [-1.0, 0.0]]), np.array([-1.0, -1.0]), 0.3
        )
    with pytest.raises(RuntimeError, match="zero-Jacobian"):
        project_qp(np.array([0.2, 0.0]), np.zeros((1, 2)), np.array([-1.0]), 0.3)
    with pytest.raises(RuntimeError, match="infeasible|Infeasible"):
        project_qp(
            np.array([0.2, 0.0]), np.array([[1.0, 0.0], [-1.0, 0.0]]), np.array([-1.0, -1.0]), 3.0
        )


def test_projection_obeys_active_l2_trust_region():
    pytest.importorskip("quadprog")
    p, _ = project_qp(np.array([0.0, 1.0]), np.array([[-1.0, 0.0]]), np.array([-0.9]), 1.0)
    np.testing.assert_allclose(p, np.array([0.9, np.sqrt(0.19)]), atol=2e-9, rtol=0)
    assert np.linalg.norm(p) <= 1 + 1e-10


def test_all_k_junction_intervals_are_checked():
    class ObjectiveStub:
        pass

    obj = ObjectiveStub()
    obj.k = torch.tensor([0.01, 0.1, 1.0, 10.0, 20.0, 100.0], dtype=torch.float64)
    obj.slope_scale = torch.ones(5, dtype=torch.float64)
    obj.config = {"constraints": {"monotonicity_margin": 0.0001}}
    s = torch.tensor([[6.0, 5.0, 4.0, 4.1, 3.0, 2.0]], dtype=torch.float64)
    values = strict_slope_residuals(s, obj)
    assert values.shape == (1, 5) and values[0, 2] > 0


def test_zero_negative_residual_has_exact_zero_gradient():
    s = torch.tensor([-1.0, -2.0], dtype=torch.float64, requires_grad=True)
    loss = POLICY.focused_penalty({"nonviolating": s}, topk=32)
    (grad,) = torch.autograd.grad(loss, s)
    assert loss == 0 and torch.equal(grad, torch.zeros_like(grad))


def test_quintic_gamma_geometry_and_vjp_preserve_tail_locality():
    from scipy.interpolate import make_interp_spline

    path = (
        Path(__file__).resolve().parents[1]
        / "results/experimental_gradient_optimization/physical_initial.csv"
    )
    values = np.loadtxt(path, delimiter=",", skiprows=1)
    r, n = (torch.tensor(v, dtype=torch.float64) for v in values.T[:2])

    class ObjectiveStub:
        pass

    obj = ObjectiveStub()
    obj.k = torch.tensor([0.01, 0.1, 1.0, 10.0, 20.0, 100.0], dtype=torch.float64)
    obj.config = {"physics": {"small_r_max": 0.001}}
    constraints = InitialConstraints(r, n, obj)
    leaf = n.clone().requires_grad_()
    gamma, prime, small = constraints.gamma_fields(leaf)
    independent = make_interp_spline(np.log(values[:, 0]), np.log(values[:, 1]), k=5)
    np.testing.assert_allclose(
        gamma.detach(), 0.5 * independent(constraints.gamma_x.numpy(), 1), atol=3e-12, rtol=1e-10
    )
    np.testing.assert_allclose(
        prime[-1].detach(),
        0.5 * independent(constraints.gamma_x[-1].item(), 2),
        atol=1e-24,
        rtol=1e-10,
    )
    (tail_grad,) = torch.autograd.grad(prime[-1], leaf, retain_graph=True)
    assert tail_grad[r < 1].norm() < 1e-40
    assert torch.isfinite(tail_grad).all()
    direction = torch.sin(torch.arange(len(r), dtype=torch.float64)) * n * (1 - n)
    (analytic,) = torch.autograd.grad(small, leaf)
    eps = 1e-5
    fd = (
        constraints.gamma_fields(n + eps * direction)[2]
        - constraints.gamma_fields(n - eps * direction)[2]
    ) / (2 * eps)
    torch.testing.assert_close(analytic @ direction, fd, atol=1e-9, rtol=1e-6)


def test_each_previously_satisfied_constraint_is_protected():
    c = object.__new__(InitialConstraints)
    old = torch.tensor([-1.0, 1.0])
    candidate = torch.tensor([0.1, 0.2])

    def audit(n):
        return {
            "families": {
                "condition": {
                    "maximum": float(n.max()),
                    "violations": int((n > 0).sum()),
                    "focused": float(n.relu().square().sum()),
                }
            },
            "fixed_boundary_equal": True,
            "N_range": [0.0, 1.0],
        }

    c.audit = audit
    c.families = lambda n: {"condition": n}
    c.reference = old
    safe, _, failures = c.guards(candidate, audit(old))
    assert not safe and any(
        f["reason"] == "previously satisfied individual inequalities broken" for f in failures
    )


def test_aggregate_decrease_cannot_hide_worse_negative_depth_or_count():
    before = {
        "focused": 2.0,
        "maximum": 1.0,
        "worst": {"minimum": -0.1},
        "integral_logk": 3.0,
        "negative_points": 4,
    }
    after = {
        "focused": 1.0,
        "maximum": 0.9,
        "worst": {"minimum": -0.09},
        "integral_logk": 2.0,
        "negative_points": 4,
    }
    assert primary_improves(before, after)
    assert not primary_improves(before, {**after, "negative_points": 5})
    assert not primary_improves(before, {**after, "worst": {"minimum": -0.11}})
