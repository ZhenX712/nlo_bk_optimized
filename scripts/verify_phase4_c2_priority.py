"""CPU checkpoint roundtrip and reuse of an already computed matching gradient.

No new BK, DIS, numerical derivative, or physical audit is executed.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from phase4_c2_priority import OUTPUT


def run(root):
    meta = json.loads((root / "input_provenance.json").read_text())
    source = torch.load(meta["source"], map_location="cpu", weights_only=False)
    final = torch.load(root / "final.pt", map_location="cpu", weights_only=False)
    status = json.loads((root / "status.json").read_text())
    matched = None
    for file in sorted(root.glob("block_*/network/update_*/gradient.npz"), reverse=True):
        state = np.load(file.parent / "state.npz")
        audit = json.loads((file.parent / "backward.json").read_text())
        if (
            torch.equal(final["N0"], torch.from_numpy(state["N0"]))
            and float(state["C2"]) == final["C2"]
            and abs(audit["original_loss"] - status["original_loss"]) < 1e-14
        ):
            matched = file
            grads = np.load(file)
            final["gradient_reference"] = dict(
                iteration=final["iteration"],
                C2=final["C2"],
                sigma0=final["sigma0"],
                MC=100000,
                seed=7,
                maxy=10,
                source=str(file),
                matches_final_N0_and_coupling=True,
                extra_backward=0,
            )
            final["gradients"] = {
                key: torch.from_numpy(grads[key]).clone()
                for key in ("original", "BK", "combined", "N0_BK")
            }
            torch.save(final, root / "final.pt")
            break
    sys.path.insert(0, "/home/a/xie/nlobk_formal/3phase_gamma_flexible")
    from src.model import restore_model

    model = restore_model(final, "cpu")
    with torch.no_grad():
        error = float((model(final["r"]) - final["N0"]).abs().max())
    assert error < 1e-14
    assert torch.equal(final["r"], source["r"]) and torch.equal(final["k"], source["k"])
    changed = sum(
        int((source["model_state"][key] != value).sum())
        for key, value in final["model_state"].items()
        if key.startswith("amplitude_network.")
    )
    record = dict(
        iteration=final["iteration"],
        network_parameters=sum(p.numel() for p in model.amplitude_network.parameters()),
        changed_network_elements=changed,
        grid_unchanged=True,
        r_nodes=len(final["r"]),
        k_nodes=len(final["k"]),
        legacy_restore=True,
        exact_joint_state=True,
        optimizer_tensors=len(final["optimizer_state"]["param_groups"][0]["params"]),
        CPU_vs_archived_CUDA_N0_max_abs=error,
        C2=float(model.c2().detach()),
        sigma0=float(model.sigma0().detach()),
        final_gradient_reused=matched is not None,
        gradient_reference=final.get("gradient_reference"),
        high_budget_pass=status["final_high_budget"]["passed"],
    )
    (root / "checkpoint_verification.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
