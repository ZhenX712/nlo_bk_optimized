"""CPU archive verification only; no new BK, DIS, or physics-gradient checks."""

import argparse
import json
import sys
from pathlib import Path

import torch
from phase4_margin_cycles import OUTPUT
from verify_phase4_c2_frozen import equal_state


def run(root):
    status = json.loads((root / "status.json").read_text())
    meta = json.loads((root / "input_provenance.json").read_text())
    history = json.loads((root / "history.json").read_text())
    source = torch.load(meta["source"], map_location="cpu", weights_only=False)
    final = torch.load(root / "final.pt", map_location="cpu", weights_only=False)
    assert status["final_candidate_high_budget_pass"] and final["accepted"]
    assert final["iteration"] == 22 + len(history)
    assert equal_state(source["optimizer_state"], final["optimizer_state"])
    assert torch.equal(source["r"], final["r"]) and torch.equal(source["k"], final["k"])
    assert final["N0"].dtype == torch.float64 and torch.isfinite(final["N0"]).all()
    assert final["gradients"] is None and final["gradient_reference"] is None
    for row in history:
        assert not row["reasons"]
        assert row["initial"]["passed"] and row["initial"]["original_loss"] <= 2.2999
        binding = row["coupling_binding"]
        assert row["C2"] == binding["evaluated_c2"] == binding["adaptation_c2"]
        assert binding["explicit_replay"] is False
        assert row["after"]["joint_spectral_loss"] < row["before"]["joint_spectral_loss"]
    sys.path.insert(0, "/home/a/xie/nlobk_formal/3phase_gamma_flexible")
    from src.model import restore_model

    model = restore_model(final, "cpu")
    with torch.no_grad():
        error = float((model(final["r"]) - final["N0"]).abs().max())
    assert error < 1e-14
    result = dict(
        source_iteration=22,
        final_iteration=final["iteration"],
        network_parameters=sum(p.numel() for p in model.amplitude_network.parameters()),
        optimizer_unchanged=True,
        grid_unchanged=True,
        original_loss=final["original_loss"],
        C2=final["C2"],
        sigma0=final["sigma0"],
        initial_pass=final["original_initial_audit"]["passed"],
        all_cycle_coupling_bindings_match=True,
        current_BK_gradient_computed=False,
        source_BK_gradient_used=False,
        legacy_restore=True,
        CPU_vs_archived_CUDA_N0_max_abs=error,
        final_high_budget_pass=True,
        acceptance_gate="unpassed_unchanged",
    )
    (root / "checkpoint_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
