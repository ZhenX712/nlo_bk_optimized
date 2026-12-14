"""CPU-only checkpoint and restoration checks; no BK, DIS or gradient work."""

import argparse
import json
import sys
from pathlib import Path

import torch
from phase4_fit_margin import OUTPUT
from verify_phase4_c2_frozen import equal_state


def run(root):
    meta = json.loads((root / "input_provenance.json").read_text())
    source = torch.load(meta["source"], map_location="cpu", weights_only=False)
    final = torch.load(root / "final.pt", map_location="cpu", weights_only=False)
    assert final["accepted"] and final["final_500000"]["passed"]
    assert equal_state(source["optimizer_state"], final["optimizer_state"])
    assert torch.equal(source["r"], final["r"]) and torch.equal(source["k"], final["k"])
    assert final["N0"].dtype == torch.float64 and torch.isfinite(final["N0"]).all()
    assert final["gradients"] is None and final["gradient_reference"] is None
    assert not final["source_BK_gradients_used"] and not final["current_BK_gradient_computed"]
    assert final["original_loss"] <= 2.2999
    assert final["original_initial_audit"]["passed"]
    sys.path.insert(0, "/home/a/xie/nlobk_formal/3phase_gamma_flexible")
    from src.model import restore_model

    model = restore_model(final, "cpu")
    with torch.no_grad():
        error = float((model(final["r"]) - final["N0"]).abs().max())
    assert error < 1e-14
    changed = sum(
        int((value != source["model_state"][name]).sum())
        for name, value in final["model_state"].items()
        if name.startswith("amplitude_network.")
    )
    record = dict(
        source_iteration=21,
        final_iteration=final["iteration"],
        network_parameters=sum(p.numel() for p in model.amplitude_network.parameters()),
        changed_network_scalars=changed,
        optimizer_unchanged=True,
        r_nodes=len(final["r"]),
        k_nodes=len(final["k"]),
        grid_unchanged=True,
        C2=final["C2"],
        sigma0=final["sigma0"],
        N0_L2_change=float((final["N0"] - source["N0"]).norm()),
        legacy_restore=True,
        CPU_vs_saved_CUDA_N0_max_abs=error,
        original_loss=final["original_loss"],
        initial_pass=True,
        high_budget_protection_pass=True,
        stale_BK_gradient_used=False,
        current_BK_gradient_computed=False,
    )
    (root / "checkpoint_verification.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
