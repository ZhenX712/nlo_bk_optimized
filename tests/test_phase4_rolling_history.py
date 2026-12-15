"""Unit checks for physical log coordinates, window changes and BK work accounting."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase4_rolling_history import advance_controls, roll, rolling_trials, secant, stats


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
