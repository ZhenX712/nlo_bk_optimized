import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_radial_restoration import partition_statistics, stable_delta_gamma


def test_quintic_delta_gamma_matches_analytic_log_polynomial():
    x = np.linspace(-6.0, 6.0, 41)
    r = np.exp(x)
    epsilon = 1e-6
    before = 0.1 * np.exp(0.1 * x)
    after = before * np.exp(epsilon * (x * x + 0.5 * x))
    # gamma = 0.5*d(log N)/d(log r); a quadratic is reproduced exactly.
    expected = epsilon * (x + 0.25)
    np.testing.assert_allclose(stable_delta_gamma(r, before, after), expected, rtol=0, atol=5e-14)


def test_zero_update_has_exactly_zero_gamma_change():
    r = np.geomspace(1e-6, 1e3, 31)
    n = 0.1 * r / (1 + r)
    np.testing.assert_array_equal(stable_delta_gamma(r, n, n), np.zeros_like(r))


def test_discrete_contributions_preserve_sign_and_cancel_without_quadrature():
    r = np.array([0.01, 1.0, 100.0])
    contribution = np.array([2.0, -3.0, 5.0]) * np.array([-0.1, 0.2, 0.1])
    rows = partition_statistics(contribution, {"small": r < 1, "other": r >= 1})
    np.testing.assert_allclose(
        sum(row["predicted_loss_change"] for row in rows), -0.3, rtol=0, atol=2e-16
    )
    np.testing.assert_allclose(sum(row["favorable_decrease"] for row in rows), 0.8)
    np.testing.assert_allclose(sum(row["adverse_increase"] for row in rows), 0.5)
    np.testing.assert_allclose(sum(row["absolute_fraction"] for row in rows), 1.0)
    assert not np.isclose(
        sum(row["predicted_loss_change"] for row in rows), np.trapezoid(contribution, np.log(r))
    )


def test_partition_cannot_silently_omit_or_double_count_a_node():
    contribution = np.array([1.0, -1.0, 0.1])
    with pytest.raises(ValueError, match="overlapping or missing"):
        partition_statistics(contribution, {"incomplete": np.array([True, False, False])})
    with pytest.raises(ValueError, match="overlapping or missing"):
        partition_statistics(
            contribution,
            {"first": np.array([True, True, False]), "second": np.array([False, True, True])},
        )
