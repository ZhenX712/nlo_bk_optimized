"""CPU frozen-network/optimizer/checkpoint checks; no BK or DIS evaluation."""

import argparse
import json
import sys

import torch
from phase4_c2_frozen import OUTPUT


def equal_state(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_state(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal_state(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def run(root):
    meta = json.loads((root / "input_provenance.json").read_text())
    initial = torch.load(meta["source"], map_location="cpu", weights_only=False)
    final = torch.load(root / "final.pt", map_location="cpu", weights_only=False)
    network_unchanged = all(
        torch.equal(value, initial["model_state"][name])
        for name, value in final["model_state"].items()
        if name.startswith("amplitude_network.")
    )
    optimizer_unchanged = equal_state(initial["optimizer_state"], final["optimizer_state"])
    assert network_unchanged and optimizer_unchanged
    assert torch.equal(initial["N0"], final["N0"])
    assert torch.equal(initial["r"], final["r"]) and torch.equal(initial["k"], final["k"])
    sys.path.insert(0, "/home/a/xie/nlobk_formal/3phase_gamma_flexible")
    from src.model import restore_model

    model = restore_model(final, "cpu")
    with torch.no_grad():
        error = float((model(final["r"]) - final["N0"]).abs().max())
    assert error < 1e-14
    record = dict(
        iteration=final["iteration"],
        network_parameters=sum(p.numel() for p in model.amplitude_network.parameters()),
        network_unchanged=network_unchanged,
        optimizer_unchanged=optimizer_unchanged,
        N0_unchanged=True,
        grid_unchanged=True,
        r_nodes=len(final["r"]),
        k_nodes=len(final["k"]),
        legacy_restore=True,
        CPU_vs_archived_CUDA_N0_max_abs=error,
        C2=float(model.c2().detach()),
        sigma0=float(model.sigma0().detach()),
        current_BK_gradient_computed=False,
        source_gradient_reference=final.get("source_gradient_reference"),
        source_gradient_matches_final_coupling=final.get("source_gradient_matches_final_coupling"),
        high_budget_pass=final["final_500000"]["passed"],
    )
    (root / "checkpoint_verification.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=type(OUTPUT), default=OUTPUT)
    run(parser.parse_args().output)
