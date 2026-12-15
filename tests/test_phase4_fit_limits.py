"""Cheap fit-policy regression tests; no BK flow or CUDA diagnosis."""

from types import SimpleNamespace

import continue_phase2_spectral_training as driver
import torch
from continue_phase2_spectral_training import cheap_reasons, fit_residuals


def test_three_fit_rows_preserve_distinct_parameter_gradients():
    theta = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    problem = SimpleNamespace(
        config={"constraints": {"NC_chi2_limit": 2.3, "charm_chi2_limit": 3.0}},
        data=lambda: (
            None,
            2.27 + 0.3 * theta[0] + 0.7 * theta[1],
            2.25 + 0.4 * theta[0] + 0.5 * theta[1],
            2.95 + 0.6 * theta[0] - 0.4 * theta[1],
        ),
    )
    residual = fit_residuals(problem)
    torch.testing.assert_close(residual, theta.new_tensor([-0.05, -0.05, -0.0299]))
    jacobian = torch.stack(
        [torch.autograd.grad(value, theta, retain_graph=True)[0] for value in residual]
    )
    torch.testing.assert_close(jacobian, theta.new_tensor([[0.4, 0.5], [0.6, -0.4], [0.3, 0.7]]))


def audit(nc, charm=2.9, total=2.2):
    return dict(
        passed=nc <= 2.3 and charm <= 3.0,
        phase2_hard_residual_max={"positive_Y0": -0.4},
        structure={"passed": True, "gamma_conditions_pass": True},
        input_domain={"passed": True},
        original_loss=total,
        source_data_quality_pass=nc <= 2.3 and charm <= 3.0,
        fit_residuals=dict(NC=nc - 2.3, charm=charm - 3.0, total=total - 2.2999),
    )


def test_only_nc_limit_is_relaxed_and_boundary_is_exact():
    assert not cheap_reasons(audit(2.2))
    assert not cheap_reasons(audit(2.3, 3.0, 2.2999))
    assert "NC_fit_cap" in cheap_reasons(audit(2.300000001))
    assert "charm_fit_cap" in cheap_reasons(audit(2.2, 3.000000001))
    assert "total_fit_cap" in cheap_reasons(audit(2.2, total=2.299900001))


def test_nonfinite_fit_values_are_rejected():
    assert "NC_fit_cap" in cheap_reasons(audit(float("nan")))


def test_internal_margin_only_tightens_qp_total_not_formal_acceptance():
    theta = torch.tensor(2.2999, dtype=torch.float64, requires_grad=True)
    problem = SimpleNamespace(
        config={"constraints": {"NC_chi2_limit": 2.3, "charm_chi2_limit": 3.0}},
        data=lambda: (None, theta, theta * 0 + 2.2, theta * 0 + 2.9),
    )
    formal = fit_residuals(problem)
    for margin in (1e-6, 1e-5):
        search = fit_residuals(problem, total_margin=margin)
        torch.testing.assert_close(search[:2], formal[:2], rtol=0, atol=0)
        torch.testing.assert_close(search[2] - formal[2], theta.new_tensor(margin))
        assert float(torch.autograd.grad(search[2], theta)[0]) == 1.0
    assert not cheap_reasons(audit(2.2, total=2.2999))
    assert "total_fit_cap" in cheap_reasons(audit(2.2, total=2.2999 + 6.8e-8))


def test_scalar_search_preserves_selected_neural_graph(monkeypatch, tmp_path):
    """Synthetic CPU graph only; scalar rollback must not rewrite frozen weights."""

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.amplitude_network = torch.nn.Linear(1, 1).double()
            self.log_c2 = torch.nn.Parameter(
                torch.zeros((), dtype=torch.float64), requires_grad=False
            )
            self.log_sigma0 = torch.nn.Parameter(
                torch.tensor(4.4, dtype=torch.float64), requires_grad=False
            )
            self.register_buffer(
                "log_bounds", torch.tensor([[-2.0, 2.0], [4.38, 4.79]], dtype=torch.float64)
            )

        def forward(self, r):
            return self.amplitude_network(r)

        def c2(self):
            return self.log_c2.exp()

        def sigma0(self):
            return self.log_sigma0.exp()

        def scalar_constraints(self):
            return self.log_c2.new_tensor([-1.0])

    model = Model()
    problem = SimpleNamespace(
        model=model, net=model.amplitude_network, r=torch.ones(1, 1, dtype=torch.float64)
    )

    class Layer:
        bk = SimpleNamespace(_api=SimpleNamespace(last_coupling_binding={}))

        def __call__(self, n):
            return SimpleNamespace(loss=n.square().sum() * (-model.log_c2.detach().clone()).exp())

    monkeypatch.setattr(driver, "profile_sigma", lambda *args: {})
    monkeypatch.setattr(driver, "initial_audit", lambda problem: audit(2.2))
    monkeypatch.setattr(driver.old, "sync", lambda: None)
    monkeypatch.setattr(
        driver.run,
        "save_point",
        lambda path, p, out, *args: {"total_loss": float(out.loss.detach())},
    )
    monkeypatch.setattr(driver.run, "rejection", lambda *args: [])
    versions = [p._version for p in problem.net.parameters()]
    selected, _ = driver.stalled_c2_search(problem, Layer(), tmp_path, {}, 1e-3)
    assert versions == [p._version for p in problem.net.parameters()]
    selected["prepared"][0].loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in problem.net.parameters())
