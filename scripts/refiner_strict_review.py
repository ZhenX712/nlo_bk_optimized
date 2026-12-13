"""Sparse full-MP and grid evidence for evolved strict-decrease restoration targets."""

import time

import numpy as np
import torch
from adjacent_spectrum import denominator
from numerical_local import classify
from numerical_mp import calculate
from physical_amplitude import atomic_json, read
from refiner_smoothness import forward
from scipy.interpolate import make_interp_spline

from nlo_torch.spectral_refiner.objectives import residuals


def reviewer(r, n, k, bk, maxy, output):
    """Review current active Top-32 intervals; no BK Jacobian is constructed."""

    def review(working, eligible):
        started = time.monotonic()
        output.mkdir(parents=True, exist_ok=True)
        state = np.load(working / "mc100000_seed7/state.npz")
        spectra = np.load(working / "mc100000_seed7/formal_spectra.npz")["Gauss40"]
        den = denominator(k.cpu().numpy())
        slopes = np.diff(spectra, axis=-1) / den + 1e-4
        selected = np.zeros(eligible.shape, dtype=bool)
        paths, by_y = {}, {}
        for i, row in enumerate(eligible.cpu().numpy()):
            indices = np.flatnonzero(row)
            if not len(indices):
                continue
            indices = indices[np.argsort(slopes[i, indices])[-32:]]
            selected[i, indices] = True
            name = f"y_{i:02d}"
            folder = output / "states" / name
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / "candidate.npz", r=state["r"], N_after=state["NrY"][i])
            paths[name], by_y[i] = folder, indices.tolist()
        if not paths:
            atomic_json(
                output / "validation.json",
                dict(status="no_common_strict_target", seconds=time.monotonic() - started),
            )
            return torch.zeros_like(eligible)
        pairs = sorted({j for js in by_y.values() for j in js})
        references = output / "precision"
        references.mkdir(exist_ok=True)
        values = []
        for order, bits in ((24, 128), (40, 128), (40, 256)):
            calculate(paths, references, order, bits, pairs, 10)
            values.append(read(references / f"mp_{order}_{bits}.json")["data"])
        verdicts = {}
        for i, js in by_y.items():
            verdicts[i] = {}
            for j in js:
                a = classify(
                    [v[str(j)]["states"][f"y_{i:02d}"]["delta"] for v in values],
                    values[-1][str(j)]["den"],
                )
                verdicts[i][j] = a
                selected[i, j] &= a["status"] == "violation"
        atomic_json(references / "verdict.json", verdicts)
        fine_r = torch.empty(2 * len(r) - 1, device=r.device, dtype=r.dtype)
        fine_r[::2] = r
        fine_r[1::2] = ((r[:-1].log() + r[1:].log()) / 2).exp()
        initial = make_interp_spline(np.log(r.cpu()), np.log(n.cpu()), k=5)
        fine_n = torch.from_numpy(np.exp(np.minimum(initial(np.log(fine_r.cpu())), 0))).to(r.device)
        fine_n[::2] = n
        fine = forward(
            "radial_1141", fine_r, fine_n, bk, k.cpu().numpy(), maxy=maxy, output_root=output
        )
        dy = forward(
            "output_step_01", r, n, bk, k.cpu().numpy(), 0.1, maxy=maxy, output_root=output
        )
        all_slopes = residuals(torch.stack([torch.from_numpy(spectra), fine, dy]), k.cpu())[1]
        error = (all_slopes[1:] - all_slopes[0]).abs().amax(0)
        approved = torch.from_numpy(selected) & (all_slopes[0] > 4 * error)
        np.savez_compressed(
            output / "support.npz", support=approved, k=k.cpu(), error=error, slopes=all_slopes
        )
        atomic_json(
            output / "validation.json",
            dict(
                status="reviewed",
                original_points=int(eligible.sum()),
                topk_points=sum(map(len, by_y.values())),
                MP_resolved=int(selected.sum()),
                approved=int(approved.sum()),
                radial_nodes=[571, 1141],
                output_step=[0.2, 0.1],
                source_MC=100000,
                source_seed=7,
                seconds=time.monotonic() - started,
                limitation=(
                    "Sparse empirical convergence evidence, final formal checks remain unchanged"
                ),
            ),
        )
        return approved.to(eligible.device)

    return review
