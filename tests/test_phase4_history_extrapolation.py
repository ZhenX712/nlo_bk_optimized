"""Cheap algebra and unchanged nonlinear acceptance for history proposals."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase4_history_extrapolation import historical_direction, identical


def test_historical_units_include_two_unequal_secants():
    states = []
    for iteration, network, c in (
        (48, [0.0, 0.0], 0.0),
        (53, [2.0, 4.0], 0.008),
        (58, [5.0, 10.0], 0.015),
    ):
        states.append(
            dict(
                iteration=iteration,
                joint_state={
                    "amplitude_network.w": torch.tensor(network, dtype=torch.float64),
                    "log_c2": torch.tensor(c, dtype=torch.float64),
                },
            )
        )
    direction, c_step, info = historical_direction(states, ["w"])
    torch.testing.assert_close(direction, torch.tensor([1.0, 2.0], dtype=torch.float64))
    assert c_step == pytest.approx(0.003)
    assert info["first_norm"] != info["second_norm"]
    assert info["cosine"] == pytest.approx(1.0)
    # Two historical cycles extrapolate the complete network and scalar direction.
    torch.testing.assert_close(
        states[-1]["joint_state"]["amplitude_network.w"] + 2 * direction,
        torch.tensor([7.0, 14.0], dtype=torch.float64),
    )


def test_nonmatching_history_is_rejected():
    states = [dict(iteration=i) for i in (48, 52, 58)]
    with pytest.raises(AssertionError):
        historical_direction(states, ["w"])


def test_nested_tensor_calibration_requires_exact_values():
    a = {"static": {"scales": torch.tensor([1.0, 2.0], dtype=torch.float64)}}
    b = {"static": {"scales": torch.tensor([1.0, 2.0], dtype=torch.float64)}}
    assert identical(a, b)
    b["static"]["scales"][1] += 1e-12
    assert not identical(a, b)
