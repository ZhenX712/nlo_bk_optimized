"""Scheduling-only unit tests; no BK forward or coupling differentiation."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase4_alternating_scalars import next_adaptive_increment


def row(accepted, loss=None):
    return dict(
        status="accepted_C2_block" if accepted else "rejected_dynamic",
        after=dict(joint_spectral_loss=loss),
    )


def test_expand_only_after_two_accepted_decreasing_values():
    delta, _ = next_adaptive_increment([row(True, 20), row(True, 18)])
    assert delta == 0.024
    delta, _ = next_adaptive_increment([row(True, 18), row(True, 20)])
    assert delta == pytest.approx(0.009)


def test_bracket_a_failed_larger_trial_without_another_expansion():
    delta, _ = next_adaptive_increment([row(True, 20), row(False, 21)])
    assert 0.006 < delta < 0.012
    assert delta == pytest.approx(0.009)


def test_shrink_from_feasible_parent_when_both_trials_fail():
    delta, _ = next_adaptive_increment([row(False, 22), row(False, 23)])
    assert delta == 0.003
    with pytest.raises(ValueError, match="Two"):
        next_adaptive_increment([row(True, 20)])
