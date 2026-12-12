"""Small checks for diagnostics, without BK training or large replay dependencies."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np
import pytest
import torch
from adaptive_restoration import base, controller, kkt, read
from radial_ablation import Restricted, masks
from restoration_long import audit_grid, intervals


def test_projected_kkt_scaled_and_unscaled(tmp_path):
    pytest.importorskip("quadprog")
    A = np.array([[3.0, 0], [0, 0]])
    q = dict(
        direction=np.array([0.3, 0.4]),
        radius=0.5,
        A=A,
        b=np.array([0.3, 0.0]),
        indices=np.array([0, 1]),
    )
    p, _ = base.project_qp(q["direction"], A, q["b"], 0.5)
    report = kkt(
        q,
        {"constraint_family_sizes": {"Y0_positive": 2}},
        np.arange(2),
        np.array([1.0, 2.0]),
        tmp_path,
        p,
    )
    assert max(report[key] for key in ["stationarity", "primal", "dual", "complementarity"]) < 1e-12
    row = read(tmp_path / "kkt.json")["rows"][0]
    assert row["row_norm"] == 3 and row["dual_p"] == pytest.approx(0.2 / 3)
    assert report["trust_multiplier"] == 0 and row["k"] == 1.0


def test_trust_region_distinguishes_projection_and_l2_multiplier(tmp_path):
    pytest.importorskip("quadprog")
    q = dict(
        direction=np.array([0.0, 1.0]),
        radius=1.0,
        A=np.array([[-1.0, 0]]),
        b=np.array([-0.9]),
        indices=np.array([0]),
    )
    p, _ = base.project_qp(q["direction"], q["A"], q["b"], 1.0)
    rep = kkt(
        q,
        {"constraint_family_sizes": {"Y0_positive": 1}},
        np.arange(2),
        np.array([1.0, 2.0]),
        tmp_path,
        p,
    )
    assert rep["trust_multiplier"] > 0 and rep["complementarity"] < 1e-9
    assert rep["stationarity"] < 1e-12 and rep["ratio"] == pytest.approx(1.0)


def test_controller_does_not_expand_interior():
    assert controller(0.1, 0.97, 0.92) == 0.1
    assert controller(0.1, 0.97, 0.96) == 0.2
    assert controller(0.1, 0.9, 0.99) == 0.1
    assert controller(0.1, 0.49, 0.99) == 0.05


def test_working_coordinates_preserve_nonzero_historical_logits():
    r = torch.tensor([0.001, 0.1, 1.0, 1.199, 3.702, 4.0, 10.0, 100.0], dtype=torch.float64)
    n = torch.linspace(0.01, 1, len(r), dtype=torch.float64)
    model = base.FullGridLogits(n)
    with torch.no_grad():
        model.logits.add_(0.01)
    before = model().detach()
    options = masks(r, model.active)
    assert torch.equal(options["B"] | options["D"], model.active) and not bool(
        (options["B"] & options["D"]).any()
    )
    for active in options.values():
        sub = Restricted(model, active)
        z = model.logits[active].detach()
        assert torch.equal(base.amplitude_from_active(sub, z), before)
        trial = base.amplitude_from_active(sub, z + 0.001)
        assert torch.equal(trial[~active], before[~active]) and bool(
            (trial[active] > before[active]).all()
        )
    assert torch.equal(model(), before)


def test_original_positive_scope_differs_from_additional_grid():
    k = np.array([0.1, 1, 2, 10, 20, 100.0])
    y = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
    s = np.tile(np.array([10.0, 9.0, 8.0, 7.0, 6.0, 5.0]), (6, 1))
    s[1, 1] = s[2, 3] = s[3, 1] = s[4, 0] = -1
    s[4, -1] = 0
    cfg = {
        "constraints": dict(
            window=[1.0, 10.0],
            positive_floor=1e-12,
            tail_min=20.0,
            monotonicity_margin=1e-4,
            monotonicity_y=[0],
            monotonicity_mode="strict_decrease",
        )
    }
    result = audit_grid(y, k, s, cfg)
    assert (
        result["formal_pass_observed"] and not result["all_positive"] and not result["all_strict"]
    )
    s[-1, 4] = -1e-20
    assert not audit_grid(y, k, s, cfg)["formal_pass_observed"]


def test_disconnected_and_endpoint_intervals():
    a = intervals(np.arange(1.0, 7), np.array([-1.0, 0.0, -3.0, -2.0, 0.0, -1.0]))
    assert [r["count"] for r in a] == [1, 2, 1]
    assert [r["width"] for r in a] == [0, 1, 0]


def test_local_worsening_does_not_mask_secondary_slice():
    from adaptive_restoration import local_worsening

    old = dict(
        y=2,
        negative_points=3,
        below_floor=3,
        maximum=0.1,
        integral_logk=0.03,
        rising_intervals=2,
        strict_decrease_violations=2,
        minimum=-0.001,
    )
    new = dict(old, negative_points=2, rising_intervals=3, minimum=-0.002)
    assert local_worsening({"by_y": [old]}, {"by_y": [new]}) == [
        dict(y=2, fields=["rising_intervals", "negative_depth"])
    ]


def test_production_quadrature_parallel_chunks_keep_global_panel_count(tmp_path):
    from adaptive_restoration import audited_gauss

    r = np.geomspace(1.0e-6, 1.0e3, 160)
    y = np.array([0.0, 0.2])
    k = np.geomspace(0.01, 0.2, 39)
    logs = np.log(1.0 - np.exp(-(r[None, :] ** 1.4) * np.array([0.04, 0.06])[:, None]))
    a, b = audited_gauss(tmp_path, r, logs, k, y)
    for actual, order in [(a, 24), (b, 40)]:
        full = base.formal_module("quadrature").gauss_spectra(r, logs, k, order=order)
        np.testing.assert_allclose(actual, full, rtol=5e-15, atol=5e-13)


def test_response_intervals_disjoint_at_exact_edges():
    pytest.importorskip("matplotlib")
    from restoration_response import band_partition

    r = np.array([0.9, 1.0, 1.199, 3.702, 4.0, 10.0])
    a = band_partition(r)
    assert np.all(a.sum(0) == 1)
    assert a.argmax(0).tolist() == [0, 1, 2, 2, 3, 4]


def test_nodal_windows_use_absolute_mass_even_when_signed_total_is_zero():
    pytest.importorskip("matplotlib")
    from restoration_attribution import windows

    r = np.array([0.1, 1.0, 3.0, 9.0, 12.0])
    c = np.array([0.0, -0.3, 0.5, -0.2, 0.0])
    output = windows(r, c)
    assert output["q05"] == 1 and output["q95"] == 9
    assert output["peak"] == 3 and output["r1_4"] == pytest.approx(0.8)


def test_exchange_probes_dont_read_future_or_ablation_failures(tmp_path, monkeypatch):
    import adaptive_restoration as runner

    monkeypatch.setattr(runner, "R", tmp_path)

    def fake(folder, r):
        path = tmp_path / folder
        path.mkdir(parents=True)
        runner.atomic_json(path / "proposal.json", dict(extrema=dict(passed=False, r_at_max=r)))

    fake("radial_ablation/B/qp_00", 6.1)
    fake("proposals/step_08/try_00", 1.6)
    assert not len(runner.exchange_probes(7))
    fake("proposals/step_06/try_01", 0.53)
    assert not len(runner.exchange_probes(6))
    points = runner.exchange_probes(7)
    assert np.log(0.53) in points
    assert points.max() < 0
    assert (np.diff(points) > 0).all()


def test_candidate_needs_all_budgets_and_independent_formal_improvement(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import adaptive_restoration as runner

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "log", lambda *args, **kwargs: None)

    def metrics(loss):
        return dict(
            focused=loss,
            maximum=loss,
            worst=dict(minimum=-loss),
            integral_logk=loss,
            negative_points=1,
            by_y=[
                dict(
                    y=0.0,
                    minimum=1.0,
                    below_floor=0,
                    strict_decrease_violations=0,
                    negative_points=0,
                    maximum=0.0,
                    integral_logk=0.0,
                    rising_intervals=0,
                )
            ],
        )

    old = dict(metrics=metrics(2.0), formal_metrics=metrics(2.0))

    def after(path, mc, seed):
        return dict(
            metrics=metrics(1.0),
            formal_metrics=metrics(
                3.0 if (mc, seed) == runner.CONFIGS[-1] and path.name == "bad" else 1.0
            ),
        )

    obj = SimpleNamespace(
        parent=tmp_path / "parent", priors={cfg: old for cfg in runner.CONFIGS}, evaluate=after
    )
    for name, expected in [("bad", "rejected"), ("good", "cross_validated")]:
        folder = tmp_path / name
        folder.mkdir()
        runner.atomic_json(
            folder / "proposal.json", dict(parent="parent", passed=True, predicted=1.0)
        )
        result = runner.Run.validate(obj, folder, runner.CONFIGS[:3])
        assert result["status"] == "provisional"
        result = runner.Run.validate(obj, folder, runner.CONFIGS)
        assert result["status"] == expected
        assert len(result["checks"]) == 4
