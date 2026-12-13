"""NN5 grid/time contrasts with exactly the same recorded importance geometry."""

import time
from dataclasses import replace

import numpy as np
import torch
from adaptive_restoration import audited_gauss
from physical_amplitude import atomic_json, pt
from refiner_archive import Q

from nlo_torch.bk.differentiable import AcceptedStep, solve_bk_differentiable

if __name__ == "__main__":
    torch.set_num_threads(2)
    root = Q / "network/network_5"
    output = root / "strict_review/frozen_grid"
    output.mkdir(exist_ok=True)
    base = np.load(root / "refinement/start/mc100000_seed7/state.npz")
    fine = np.load(root / "strict_review/radial_1141/trajectory.npz")
    plan = pt(root / "refinement/start/mc100000_seed7/replay.pt").to("cuda")
    r, n, rf, nf = [
        torch.from_numpy(x).cuda() for x in (base["r"], base["N0"], fine["r"], fine["N"][0])
    ]
    fine_bk = replace(plan.config, RPOINTS=len(rf) - 1)
    radial = replace(plan, r=rf, config=fine_bk)
    half = []
    for step in plan.steps:
        half.extend(
            [
                AcceptedStep(step.y, step.h / 2, step.epoch, False),
                AcceptedStep(step.y + step.h / 2, step.h / 2, step.epoch, step.output),
            ]
        )
    reduced = replace(plan, steps=half)
    for label, grid, initial, record in (
        ("radial_shared", rf, nf, radial),
        ("half_h_shared", r, n, reduced),
    ):
        path = output / label
        path.mkdir(exist_ok=True)
        if not (path / "trajectory.npz").exists():
            start = time.monotonic()
            with torch.no_grad():
                result = solve_bk_differentiable(
                    grid, initial, record.config, record.maxy, record.seed, replay=record
                )
            np.savez_compressed(
                path / "trajectory.npz", r=grid.cpu(), y=result.y.cpu(), N=result.N.cpu()
            )
            atomic_json(
                path / "timing.json",
                dict(
                    seconds=time.monotonic() - start,
                    adaptive_decisions_frozen=True,
                    steps=len(record.steps),
                    epochs=record.metadata()["epochs"],
                ),
            )
        a = np.load(path / "trajectory.npz")
        audited_gauss(path, a["r"], np.log(a["N"]), np.load(root / "input.npz")["k"], a["y"])
    values = {
        name: np.load(output / name / "formal_spectra.npz")["Gauss40"]
        for name in ("radial_shared", "half_h_shared")
    }
    coarse = np.load(root / "refinement/start/mc100000_seed7/formal_spectra.npz")["Gauss40"]
    k = np.load(root / "input.npz")["k"]
    from adjacent_spectrum import denominator

    data = {name: np.diff(v - coarse, axis=-1) / denominator(k) for name, v in values.items()}
    atomic_json(
        output / "comparison.json",
        dict(
            max_spectrum_difference={
                name: float(abs(v - coarse).max()) for name, v in values.items()
            },
            max_slope_difference={name: float(abs(v).max()) for name, v in data.items()},
            limitations=(
                "Diagnostic fixed sampling/steps, not a replacement production forward "
                "or acceptance gate"
            ),
        ),
    )
    np.savez_compressed(
        output / "comparison.npz",
        k=k,
        coarse=coarse,
        **values,
        **{k + "_slope_difference": v for k, v in data.items()},
    )
    print("FROZEN_GRID_COMPLETE", flush=True)
