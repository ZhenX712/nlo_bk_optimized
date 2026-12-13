"""Separate shared-sampling grid response from fresh importance adaptation at NN5."""

import time

import numpy as np
import torch
from physical_amplitude import atomic_json, pt
from refiner_archive import Q

from nlo_torch.bk.differentiable import derivative_components

if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    root = Q / "network/network_5"
    out = root / "strict_review/rhs_grid_diagnostic.json"
    if out.exists():
        raise SystemExit(0)
    original = np.load(root / "refinement/start/mc100000_seed7/state.npz")
    fine = np.load(root / "strict_review/radial_1141/trajectory.npz")
    first = pt(root / "refinement/start/mc100000_seed7/replay.pt")
    second = pt(root / "strict_review/radial_1141/replay.pt")
    assert first.method == second.method == "adaptive"
    assert torch.equal(first.epochs[0].points, second.epochs[0].points), "Raw Sobol points differ"
    np.testing.assert_array_equal(original["N0"], fine["N"][0, ::2])
    np.testing.assert_array_equal(original["r"], fine["r"][::2])
    r, n, rf, nf = [
        torch.from_numpy(v).cuda() for v in (original["r"], original["N0"], fine["r"], fine["N"][0])
    ]
    common = first.epochs[min(first.epochs)].prepared.cuda()
    fresh = second.epochs[min(second.epochs)].prepared.cuda()
    start = time.monotonic()
    with torch.no_grad():
        base = derivative_components(
            r,
            n,
            first.config,
            common,
            radial_order=first.radial_order,
            angular_order=first.angular_order,
        )
        shared = derivative_components(
            rf,
            nf,
            second.config,
            common,
            radial_order=second.radial_order,
            angular_order=second.angular_order,
        )
        adapted = derivative_components(
            rf,
            nf,
            second.config,
            fresh,
            radial_order=second.radial_order,
            angular_order=second.angular_order,
        )
    a, b, c = [
        np.stack([v.detach().cpu().numpy() for v in values]) for values in (base, shared, adapted)
    ]
    records = {}
    for i, name in enumerate(("K1", "K2", "Kf", "RHS")):
        grid, adapt = b[i, ::2] - a[i], c[i, ::2] - b[i, ::2]
        records[name] = dict(
            coarse_max=float(abs(a[i]).max()),
            shared_sampling_grid_error=float(abs(grid).max()),
            fresh_adaptation_effect=float(abs(adapt).max()),
            grid_error_radius=float(original["r"][abs(grid).argmax()]),
        )
    difference = fine["N"][:, ::2] - original["NrY"]
    atomic_json(
        out,
        dict(
            components=records,
            seconds=time.monotonic() - start,
            trajectory_max_by_y=abs(difference).max(-1).tolist(),
            epochs_changed=first.metadata()["epochs"] != second.metadata()["epochs"],
            limitation=(
                "Shared-sampling grid response combines spline and native K1 discretization; "
                "it does not yet isolate time-integration amplification."
            ),
        ),
    )
    np.savez_compressed(
        out.with_suffix(".npz"),
        r=original["r"],
        coarse=a,
        fine_shared=b[:, ::2],
        fine_fresh=c[:, ::2],
        trajectory_difference=difference,
    )
    print("RHS_GRID", records, flush=True)
