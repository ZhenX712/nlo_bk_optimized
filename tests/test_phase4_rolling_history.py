"""Unit checks for physical log coordinates, window changes and BK work accounting."""

import json
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase4_rolling_history import (
    advance_controls,
    checked_binding,
    roll,
    rolling_trials,
    saved_projection,
    secant,
    stats,
)


def test_iteration82_exact_host_and_device_coupling_paths():
    logc = 0.3058959346920481
    model = 1.3578409950539079
    host = math.exp(logc)
    assert host == math.nextafter(model, math.inf)
    binding = dict(
        evaluated_c2=host, adaptation_c2=host, nominal_config_c2=model, explicit_replay=False
    )
    assert checked_binding(binding, logc, model)["host_minus_model_ulp"] == 1
    assert (
        checked_binding(dict(binding, nominal_config_c2=host), logc, host)["host_minus_model_ulp"]
        == 0
    )
    for change in (
        dict(evaluated_c2=model),
        dict(adaptation_c2=model),
        dict(adaptation_c2=model, evaluated_c2=model),
        dict(explicit_replay=True),
        dict(nominal_config_c2=host),
        dict(log_c2=logc + 1e-5),
    ):
        with pytest.raises(ValueError):
            checked_binding(dict(binding, **change), logc, model)
    stale = math.nextafter(model, 0)
    with pytest.raises(ValueError):
        checked_binding(dict(binding, nominal_config_c2=stale), logc, stale)


def test_recovered_projection_requires_the_same_direction_and_log_c2(tmp_path):
    projection = tmp_path / "projection"
    projection.mkdir()
    step = torch.tensor([0.1, 0.2, 0.019511999999999797, 0.05], dtype=torch.float64)
    parent = dict(log_c2=step.new_tensor(0.2863839346920483), log_sigma0=step.new_tensor(4.4))
    state = dict(log_c2=parent["log_c2"] + step[-2], log_sigma0=parent["log_sigma0"])
    torch.save(
        dict(joint_state=state, proposed_direction=step[:-2], corrected_direction=step[:-2] / 2),
        projection / "provisional.pt",
    )
    (projection / "cheap.json").write_text(
        json.dumps(dict(delta_log_c2=float(step[-2]), fit_safety_margin=1e-5, reasons=[]))
    )
    saved = saved_projection(tmp_path, parent, step)
    assert torch.equal(saved["correction"], step[:-2] / 2)
    assert saved["record"]["delta_log_sigma0"] == 0
    with pytest.raises(ValueError):
        saved_projection(tmp_path, dict(parent, log_c2=parent["log_c2"] + 0.001), step)
    other_step = step.clone()
    other_step[0] *= -1
    with pytest.raises(ValueError):
        saved_projection(tmp_path, parent, other_step)


def test_window_retains_latest_five_accepted_joint_moves():
    x = torch.tensor([3.0, 0.1, 4.4], dtype=torch.float64)
    w = [(74, x)]
    for i in range(75, 80):
        w = roll(w, i, w[-1][1] + x)
    first = next(rolling_trials(w, 2, 5))
    torch.testing.assert_close(first[2], 2 * x)
    with pytest.raises(ValueError):
        roll(w, 81, x)
    new = roll(w, 80, w[-1][1] + 2 * x)
    assert [i for i, _ in new] == [75, 76, 77, 78, 79, 80]
    torch.testing.assert_close(secant(new), 1.2 * x)
    torch.testing.assert_close(secant(new, 2), 1.5 * x)
    assert advance_controls("history", 2, 5, 1) == (3, 5)
    assert advance_controls("history", 3, 5, 1) == (4, 5)
    assert advance_controls("gradient", 1, 5, 2)[1] == 2


def test_calls_count_rejections_and_graph_reuse_separately():
    trial = dict(family="history", multiplier=2.0, BK_forward=True, accepted=False)
    accepted = dict(trial, accepted=True, actual_decrease=0.01)
    g = dict(reused_forward=True, backward_seconds=100)
    measured = stats([trial, dict(trial, BK_forward=False), accepted], [g], [accepted], 300)
    assert measured["candidate_forwards"] == 2 and measured["gradient_forwards"] == 0
    assert measured["native_backwards"] == 1 and measured["cheap_rejections"] == 1
    assert measured["by_strategy"]["history_2x"]["rate_per_forward"] == 0.5
    assert measured["loss_decrease_per_minute"] == pytest.approx(0.002)
