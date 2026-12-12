"""Actual physical-initial FD checks: frozen branches versus production masks."""

import argparse
import time
import traceback
from pathlib import Path

import torch
from constrained_initial_state_optimization import (
    PREVIOUS,
    amplitude_from_active,
    atomic_json,
    forward,
    restoration_loss,
    setup,
)

from nlo_torch.bk.frozen_mask_diagnostics import capture_stages, replay_stages


@torch.no_grad()
def run(output, eps):
    r, n, k, bk, config, obj, model = setup(output)
    output = Path(output)
    folder = output / "physical_direction_validation"
    folder.mkdir(exist_ok=True)
    gradients = torch.load(output / "analysis_mc100000/gradients.pt", weights_only=False)
    g = gradients["gradients"]["positive_all_y"]["logits"].cuda()
    d = -g[model.active] / g[model.active].norm()
    plan_path = PREVIOUS / "cross_mc100000_seed7_initial/replay.pt"
    if not plan_path.exists():
        plan_path = output / "analysis_mc100000/baseline/replay.pt"
    plan = torch.load(plan_path, weights_only=False).to("cuda")
    base = gradients["NrY"].cuda()
    baseline_loss = float(restoration_loss(obj.spectra(base), obj))
    analytic = float(g[model.active] @ d)
    record = dict(
        experimental=True,
        source="original archived smooth_y0_old_emulator_seed_22",
        samples=100000,
        seed=7,
        objective="actual negative-spectrum max plus Top-K restoration",
        baseline_loss=baseline_loss,
        analytic=analytic,
        frozen_masks_checks=[],
        dynamic_masks_checks=[],
        atol=2e-6,
        rtol=5e-4,
        scope="FD uses identical sampling, importance grids and accepted RK stages. Production UV masks remain dynamic in the production comparison; fresh adaptive descent is checked separately during optimization.",
    )
    atomic_json(folder / "directional_checks.json", record)
    masks = folder / "stage_masks"
    if not (masks / "index.pt").exists():
        flow, index = capture_stages(r, n, plan, masks)
        record.update(captured_stages=len(index), capture_max_abs=float((flow - base).abs().max()))
        atomic_json(folder / "directional_checks.json", record)
    else:
        record["captured_stages"] = len(torch.load(masks / "index.pt", weights_only=False)["index"])
        record["accepted_steps"] = len(plan.steps)
    for h in eps:
        for mode in (
            "production_dynamic_masks",
            "fixed_UV",
            "fixed_UV_and_other_amplitude_branches",
        ):
            start = time.perf_counter()
            values = []
            try:
                for sign in (1, -1):
                    initial = amplitude_from_active(model, sign * h * d)
                    if mode == "production_dynamic_masks":
                        f, s, _ = forward(r, initial, bk, 100000, 7, obj, replay=plan)
                        loss = restoration_loss(s, obj)
                    else:
                        trajectory, _ = replay_stages(
                            r, initial, plan, masks, freeze_other=mode.endswith("branches")
                        )
                        loss = restoration_loss(obj.spectra(trajectory), obj)
                    values.append(float(loss))
                fd = (values[0] - values[1]) / (2 * h)
                residual = fd - analytic
                entry = dict(
                    eps=h,
                    mode=mode,
                    FD=fd,
                    residual=residual,
                    relative_error=abs(residual) / max(abs(analytic), 1e-30),
                    passed=abs(residual) <= 2e-6 + 5e-4 * abs(analytic),
                    seconds=time.perf_counter() - start,
                    values=values,
                )
            except FloatingPointError as exc:
                entry = dict(
                    eps=h,
                    mode=mode,
                    passed=False,
                    error=str(exc),
                    seconds=time.perf_counter() - start,
                    scope="No clipping or log-domain repair applied; this fixed-branch FD is unresolved",
                )
            target = (
                "dynamic_masks_checks"
                if mode == "production_dynamic_masks"
                else "frozen_masks_checks"
            )
            record[target].append(entry)
            atomic_json(folder / "directional_checks.json", record)
            print(entry, flush=True)
    record["complete"] = True
    atomic_json(folder / "directional_checks.json", record)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="results/constrained_gradient_optimization")
    p.add_argument("--eps", type=float, nargs="+", default=[1e-5, 3e-6])
    a = p.parse_args()
    try:
        run(a.output, a.eps)
    except Exception:
        folder = Path(a.output) / "physical_direction_validation"
        folder.mkdir(exist_ok=True)
        (folder / "failure.txt").write_text(traceback.format_exc())
        raise
