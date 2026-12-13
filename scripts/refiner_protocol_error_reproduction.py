"""Reproduce withdrawn protocol errors, isolated from valid acceptance data."""

import time

import numpy as np
import torch
from physical_amplitude import atomic_json, pt
from refiner_archive import Q

from nlo_torch.bk.differentiable import solve_bk_differentiable

if __name__ == "__main__":
    for name, y, method in [("adaptive_default32", 2, "adaptive"), ("fixed_default32", 4, "fixed")]:
        out = Q / "protocol_invalid_default_dtype_1947/reproduction" / name
        out.mkdir(parents=True, exist_ok=True)
        if (out / "diagnosis.json").exists():
            continue
        root = Q / f"gradient_acceptance/100000/results/large_571_y{y}_mc100000"
        reference = pt(str(root) + ".trajectory.pt")
        plan = pt(str(root) + ".replay.pt")
        r, n = reference["r"].cuda(), reference["N"][0].cuda()
        torch.set_default_dtype(torch.float32)
        t = time.monotonic()
        with torch.no_grad():
            f = solve_bk_differentiable(r, n, plan.config, float(y), plan.seed, method=method)
        delta = (f.N.cpu() - reference["N"]).abs()
        bank = next(iter(f.replay.epochs.values())).points.cpu()
        original = next(iter(plan.epochs.values())).points
        point_error = (bank - original).abs()
        np.savez_compressed(
            out / "trajectory.npz",
            r=r.cpu(),
            N0=n.cpu(),
            y=f.y.cpu(),
            N=f.N.cpu(),
            reference=reference["N"],
            delta=delta,
            sample_first=bank[0],
            reference_sample_first=original[0],
        )
        torch.save(f.replay.to("cpu"), out / "replay.pt")
        early = torch.nonzero(delta.max(-1).values > 1e-12).flatten()
        atomic_json(
            out / "diagnosis.json",
            dict(
                valid_for_acceptance=False,
                intended_method=plan.method,
                actual_method=f.replay.method,
                intended_default_dtype="torch.float64",
                actual_default_dtype=str(torch.get_default_dtype()),
                tensor_dtype=str(f.N.dtype),
                sampling_tensor_dtype=str(bank.dtype),
                sampling_point_max_abs=float(point_error.max()),
                changed_point_rows=torch.nonzero(point_error.max(-1).values > 0).flatten().tolist(),
                trajectory_error_by_y=delta.max(-1).values.tolist(),
                first_mismatch_y=float(f.y[early[0]]) if len(early) else None,
                reference_steps=len(plan.steps),
                actual_steps=len(f.replay.steps),
                error_max_abs=float(delta.max()),
                seconds=time.monotonic() - t,
                observation=(
                    "FP64 output tensor dtype alone does not certify FP64 sampling initialization"
                ),
            ),
        )
        print("WITHDRAWN_PROTOCOL_REPRO", name, float(delta.max()), flush=True)
