"""The search reserve must never relax or replace the formal fitting cap."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase4_c2_frozen import CheapFeasibility
from phase4_margin_cycles import CAP, ReservedFeasibility, search_reserve


def test_search_reserve_covers_observed_repeatability_and_stays_inside_cap():
    repeats = [2.1, 2.1 + 1e-9, 2.1 - 1e-9]
    result = search_reserve(repeats, 2.299899)
    assert result["total"] >= 8 * (max(repeats) - min(repeats))
    assert 2.299899 < result["search_loss_cap"] < CAP
    assert result["formal_loss_cap"] == CAP == 2.2999
    exact = search_reserve([2.2] * 8, 2.2)
    assert exact["total"] > 0
    assert 2.2 < exact["search_loss_cap"] < CAP


def test_internal_reserve_rejection_preserves_formal_pass_and_is_idempotent(monkeypatch, tmp_path):
    row = dict(
        feasible=True,
        reasons=[],
        initial=dict(original_loss=2.29985, chi2_cap_pass=True, passed=True),
    )
    monkeypatch.setattr(CheapFeasibility, "__call__", lambda self, x: row)
    checker = object.__new__(ReservedFeasibility)
    checker.reserve = dict(search_loss_cap=2.2998, formal_loss_cap=CAP)
    checker.root, checker.records = tmp_path, [row]
    result = checker(0.0)
    assert not result["feasible"]
    assert result["initial"]["chi2_cap_pass"] and result["initial"]["passed"]
    assert checker(0.0)["reasons"] == ["internal_search_fit_reserve"]
