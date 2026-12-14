"""One iteration16 log(C2) direction using the EXISTING frozen-mask diagnostic.

No new solver, gradient formula or physical kernel. Dynamic-mask failures remain
failures; a frozen-branch pass is separately identified and is not acceptance_gate.
"""

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from nlo_torch.bk.frozen_mask_diagnostics import capture_stages, replay_stages
from nlo_torch.spectral_refiner import DifferentiableBKSpectralLoss
from nlo_torch.spectral_refiner.api import fp64_sampling_scope, rapidity_indices
from nlo_torch.spectral_refiner.backend import objective


def run(root, epsilon, uv_only=False):
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(4)
    archive = root / "validation/frozen_coupling"
    path = root / "validation" / ("frozen_coupling_uv" if uv_only else "frozen_coupling")
    path.mkdir(exist_ok=True)
    state = np.load(root / "validation/stage_cache/state.npz")
    full = np.load(root / "validation/stage_cache/full_spectra.npz")["spectrum"]
    gradient = np.load(root / "validation/stage_cache/gradient.npz")
    checked = json.loads((root / "validation/gradient_validation.json").read_text())
    r, n, k = [torch.from_numpy(state[name]).cuda() for name in ("r", "N0", "k")]
    replay = torch.load(
        root / "validation/stage_cache/replay.pt", map_location="cpu", weights_only=False
    ).to("cuda")
    layer = DifferentiableBKSpectralLoss(r, k, replay.config, backward_mode="stage_cache")
    idx = rapidity_indices(r.new_tensor(state["flow_y"]), layer.targets)
    cot = r.new_tensor(gradient["full_spectral_cotangent"])
    folder = archive / "stage_masks"
    started = time.perf_counter()

    def spectrum(values):
        return torch.cat(
            (r.new_tensor(full[0])[None], objective(layer._api).spectra(values[idx])), 0
        )

    with fp64_sampling_scope(), torch.no_grad():
        if not (folder / "index.pt").exists():
            captured, _ = capture_stages(r, n, replay, folder)
            np.savez_compressed(archive / "captured_baseline.npz", N=captured.cpu())
        else:
            captured = r.new_tensor(np.load(archive / "captured_baseline.npz")["N"])
        baseline_error = float((captured - r.new_tensor(state["NrY"])).abs().max())
        frozen, changes = replay_stages(r, n, replay, folder, freeze_other=not uv_only)
        frozen_error = float((frozen - captured).abs().max())
        frozen_spectrum = spectrum(frozen)
        spectrum_error = float((frozen_spectrum - r.new_tensor(full)).abs().max())
        results = []
        for sign in (1, -1):
            logc = math.log(replay.adaptation_c2) + sign * epsilon
            perturbed = replace(replay, config=replace(replay.config, C2=math.exp(logc)))
            values, changes = replay_stages(r, n, perturbed, folder, freeze_other=not uv_only)
            s = spectrum(values)
            results.append(s)
            np.savez_compressed(
                path / f"epsilon_{epsilon:g}_sign_{sign}.npz", NrY=values.cpu(), spectrum=s.cpu()
            )
            (path / f"branches_sign_{sign}.json").write_text(json.dumps(changes, indent=2))
            print("FROZEN_COUPLING_SIGN", epsilon, sign, flush=True)
        fd = float(((results[0] - results[1]) * cot).sum() / (2 * epsilon))
    analytic = checked["analytic_log_c2"]
    error = abs(fd - analytic)
    result = dict(
        analytic=analytic,
        finite_difference=fd,
        epsilon=epsilon,
        absolute_error=error,
        relative_error=error / abs(analytic),
        derivative_pass=error <= 2e-6 + 5e-4 * abs(analytic),
        capture_trajectory_max_abs=baseline_error,
        frozen_trajectory_max_abs=frozen_error,
        frozen_spectrum_max_abs=spectrum_error,
        baseline_pass=max(baseline_error, frozen_error, spectrum_error) < 1e-12,
        frozen_UV=True,
        frozen_existing_interpolation_branches=not uv_only,
        actual_c2=replay.adaptation_c2,
        sampling_and_RK_steps_frozen=True,
        loss_cotangent_frozen=True,
        dynamic_replay_checks="all existing failures retained",
        historical_acceptance_gate="unpassed_unchanged",
        seconds=time.perf_counter() - started,
    )
    result["passed"] = result["derivative_pass"] and result["baseline_pass"]
    (path / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print("FROZEN_COUPLING_RESULT", result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epsilon", type=float, default=1e-5)
    p.add_argument("--uv-only", action="store_true")
    a = p.parse_args()
    run(a.output, a.epsilon, a.uv_only)
