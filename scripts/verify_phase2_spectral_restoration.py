"""CPU restoration/provenance checks; do not rerun BK or original data losses."""

import argparse
import json
import sys
from pathlib import Path

import torch
from phase2_spectral_restoration import OUTPUT
from verify_phase4_c2_frozen import equal_state


def run(root):
    meta = json.loads((root / "input_provenance.json").read_text())
    final = torch.load(root / "final.pt", map_location="cpu", weights_only=False)
    source = torch.load(meta["source"], map_location="cpu", weights_only=False)
    assert final["accepted"] and final["final_500000"]["passed"]
    assert not final["config"]["constraints"]["log_curvature"]["enabled"]
    assert equal_state(final["original_feasible_lbfgs"], source["feasible_lbfgs"])
    assert equal_state(final["original_optimizers"], source["optimizers"])
    assert final["original_initial_audit"]["passed"]
    assert final["original_initial_audit"]["original_loss"] <= 2.2999
    assert final["original_initial_audit"]["NC"] <= source["config"]["constraints"]["NC_chi2_limit"]
    assert (
        final["original_initial_audit"]["charm"]
        <= source["config"]["constraints"]["charm_chi2_limit"]
    )
    assert final["spectral_gradient"] is None
    for name in ("floor_violations", "strict_violations", "rising_intervals"):
        assert final["metrics"][name][0] == 0
        assert final["final_500000"]["after"][name][0] == 0
    sys.path.insert(0, "/home/a/xie/nlobk_formal/3phase_gamma_flexible")
    from src.model import restore_model

    model = restore_model(final, "cpu")
    with torch.no_grad():
        error = float((model(final["r"]) - final["N0"]).abs().max())
    assert error < 1e-14
    result = dict(
        source_phase=2,
        source_iteration=source["iteration"],
        final_iteration=final["iteration"],
        network_parameters=sum(p.numel() for p in model.amplitude_network.parameters()),
        original_optimizer_archive_unchanged=True,
        source_extra_curvature_required=False,
        current_extra_curvature_required=False,
        Y0_positive_and_strictly_decreasing=True,
        original_loss=final["original_initial_audit"]["original_loss"],
        C2=final["C2"],
        sigma0=final["sigma0"],
        source_C2_unchanged=abs(final["C2"] - source["row"]["C2"]) < 1e-14,
        CPU_vs_archived_CUDA_N0_max_abs=error,
        final_budget_improvement_and_protection_pass=True,
        smoothness_certified=False,
        acceptance_gate="unpassed_unchanged",
    )
    (root / "checkpoint_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUTPUT)
    run(p.parse_args().output)
