"""High-budget grid check of the actual unresolved positive-but-rising network case."""

import time
from dataclasses import replace

import numpy as np
import torch
from physical_amplitude import atomic_json, pt, read
from refiner_archive import SOURCE, Q
from refiner_smoothness import forward
from scipy.interpolate import make_interp_spline

from nlo_torch.spectral_refiner.objectives import residuals

if __name__ == "__main__":
    torch.set_num_threads(2)
    folder = Q / "network/network_5"
    out = folder / "strict_review/budget500000"
    out.mkdir(exist_ok=True)
    a = np.load(folder / "input.npz")
    r, n, k = [torch.from_numpy(a[x]).cuda() for x in ("r", "N0", "k")]
    bk = replace(pt(SOURCE / "mc100000_seed7/replay.pt").config, C2=float(a["C2"]))
    start = time.monotonic()
    fine_r = torch.empty(2 * len(r) - 1, device=r.device, dtype=r.dtype)
    fine_r[::2] = r
    fine_r[1::2] = ((r[:-1].log() + r[1:].log()) / 2).exp()
    spl = make_interp_spline(np.log(r.cpu()), np.log(n.cpu()), k=5)
    fine_n = torch.from_numpy(np.exp(np.minimum(spl(np.log(fine_r.cpu())), 0))).cuda()
    fine_n[::2] = n
    fine = forward(
        "radial_1141",
        fine_r,
        fine_n,
        bk,
        k.cpu().numpy(),
        maxy=3.4,
        output_root=out,
        samples=500000,
    )
    dy = forward(
        "output_step_01", r, n, bk, k.cpu().numpy(), 0.1, maxy=3.4, output_root=out, samples=500000
    )
    primary = np.load(folder / "refinement/start/mc500000_seed7/formal_spectra.npz")["Gauss40"]
    slopes = residuals(torch.stack((torch.from_numpy(primary), fine, dy)), k.cpu())[1]
    error = (slopes[1:] - slopes[0]).abs().amax(0)
    selected = torch.zeros_like(error, dtype=torch.bool)
    for i, pairs in read(folder / "strict_review/precision/verdict.json").items():
        for j, v in pairs.items():
            selected[int(i), int(j)] = v["status"] == "violation"
    mask = selected & (slopes[0] > 4 * error)
    np.savez_compressed(out / "support.npz", k=k.cpu(), support=mask, error=error, slopes=slopes)
    atomic_json(
        out / "validation.json",
        dict(
            MC=500000,
            seed=7,
            points=int(mask.sum()),
            tested=int(selected.sum()),
            radial_nodes=[571, 1141],
            output_step=[0.2, 0.1],
            seconds=time.monotonic() - start,
            radial_change=float((slopes[1] - slopes[0]).abs()[selected].max()),
            rapidity_change=float((slopes[2] - slopes[0]).abs()[selected].max()),
            original_thresholds_unchanged=True,
        ),
    )
    print("GRID_ESCALATION", int(mask.sum()), flush=True)
