"""Fresh dynamic directional checks, separate from the unchanged historical replay gate."""

import time
from dataclasses import asdict

import numpy as np
import torch
from physical_amplitude import atomic_json, pt
from refiner_archive import Q

from nlo_torch.bk.differentiable import solve_bk_differentiable

if __name__ == "__main__":
    import fcntl

    torch.set_default_dtype(torch.float64)
    root = Q / "gradient_acceptance/fresh"
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "execution.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    for mc in (100000, 500000):
        for y in (2, 4, 10):
            output = root / f"mc{mc}_y{y}.json"
            if output.exists():
                continue
            path = Q / f"gradient_acceptance/{mc}/results/large_571_y{y}_mc{mc}"
            state = pt(str(path) + ".trajectory.pt")
            plan = pt(str(path) + ".replay.pt")
            r, n = state["r"].cuda(), state["N"][0].cuda()
            g = state["gradient"].cuda()
            scale = n * (1 - n)
            d = -g * scale.square()
            d /= torch.where(scale > 0, abs(d) / torch.where(scale > 0, scale, 1.0), 0.0).max()
            weight = torch.cos(r.log()) / n.clamp_min(1e-7)
            eps = 2e-5
            values = []
            steps = []
            importance = []
            trajectories = []
            start = time.monotonic()
            with torch.no_grad():
                for sign in (0, -1, 1):
                    checkpoint = root / f"mc{mc}_y{y}_sign{sign}.pt"
                    if checkpoint.exists():
                        cached = pt(checkpoint)
                        assert torch.equal(cached["direction"], d.cpu())
                        assert cached["eps"] == eps
                        assert cached["method"] == plan.method == "adaptive"
                        final = cached["final"]
                        step_records, epochs = cached["steps"], cached["importance"]
                    else:
                        result = solve_bk_differentiable(
                            r,
                            n + sign * eps * d,
                            plan.config,
                            float(y),
                            plan.seed,
                            method=plan.method,
                        )
                        assert result.replay.method == plan.method == "adaptive"
                        final = result.N[-1].cpu()
                        if sign == 0:
                            assert (final - state["N"][-1]).abs().max() < 1e-12, (
                                "Fresh baseline protocol mismatch"
                            )
                        step_records = [asdict(s) for s in result.replay.steps]
                        epochs = {str(k): e.fingerprint() for k, e in result.replay.epochs.items()}
                        torch.save(
                            dict(
                                final=final,
                                steps=step_records,
                                importance=epochs,
                                direction=d.cpu(),
                                eps=eps,
                                method=plan.method,
                                y=result.y.cpu(),
                                N=result.N.cpu(),
                            ),
                            checkpoint,
                        )
                    trajectories.append(final)
                    values.append(float((final * weight.cpu()).sum()))
                    steps.append(step_records)
                    importance.append(epochs)
                    atomic_json(
                        root / f"mc{mc}_y{y}.progress.json",
                        dict(
                            status="running", completed_sign=sign, seconds=time.monotonic() - start
                        ),
                    )
            analytic = float(g @ d)
            fd = float(((trajectories[2] - trajectories[1]) * weight.cpu()).sum() / (2 * eps))
            actual = float(((trajectories[0] - trajectories[2]) * weight.cpu()).sum())
            np.savez_compressed(
                root / f"mc{mc}_y{y}.npz",
                r=r.cpu(),
                N0=n.cpu(),
                direction=d.cpu(),
                final=np.stack(trajectories),
                weight=weight.cpu(),
                eps=eps,
            )
            atomic_json(
                output,
                dict(
                    samples=mc,
                    maxy=y,
                    eps=eps,
                    analytic=analytic,
                    fd_fresh=fd,
                    abs_error=abs(analytic - fd),
                    original_tolerance_pass=abs(analytic - fd) <= 2e-6 + 5e-4 * abs(analytic),
                    values=values,
                    actual_negative_gradient_improvement=actual,
                    steps=steps,
                    importance=importance,
                    step_sequences_changed=[s != steps[0] for s in steps],
                    importance_changed=[e != importance[0] for e in importance],
                    baseline_max_abs=float((trajectories[0] - state["N"][-1]).abs().max()),
                    seconds=time.monotonic() - start,
                    active_loss_switches=0,
                    limitation=(
                        "Fresh adaptive/importance decisions are recomputed, not differentiated"
                    ),
                ),
            )
            print("FRESH", mc, y, analytic, fd, actual, flush=True)
    import subprocess
    import sys

    subprocess.run([sys.executable, "scripts/refiner_matched_dynamic.py"], check=True)
