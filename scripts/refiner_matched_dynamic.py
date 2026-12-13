"""Matched historical directions: isolate the combined fresh adaptation/RK change.

The two 500k Y4 perturbations also expose their Y2 prefix. This is independent
of the separate negative-gradient descent checks and never changes the gate.
"""

import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from physical_amplitude import atomic_json, pt, read
from refiner_archive import Q

from nlo_torch.bk.differentiable import solve_bk_differentiable


def materially_changed(a, b):
    if len(a) != len(b):
        return True
    return any(
        x["epoch"] != y["epoch"]
        or x["output"] != y["output"]
        or abs(x["h"] - y["h"]) > 1e-13
        or abs(x["y"] - y["y"]) > 1e-13
        for x, y in zip(a, b)
    )


def run():
    import fcntl

    torch.set_default_dtype(torch.float64)
    root = Q / "gradient_acceptance/matched_dynamic"
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "execution.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    for mc, horizon in ((100000, 2), (500000, 4)):
        labels = (2,) if horizon == 2 else (2, 4)
        if all((root / f"mc{mc}_y{y}.json").exists() for y in labels):
            continue
        source = Q / f"gradient_acceptance/{mc}/results/large_571_y{horizon}_mc{mc}"
        data = pt(str(source) + ".trajectory.pt")
        plan = pt(str(source) + ".replay.pt")
        r, n = data["r"].cuda(), data["N"][0].cuda()
        gen = torch.Generator(device="cuda").manual_seed(314159)
        d = n * (1 - n) * torch.randn(n.shape, generator=gen, device=n.device, dtype=n.dtype)
        weights = torch.cos(r.log()) / n.clamp_min(1e-7)
        eps = 2e-5
        results = []
        start = time.monotonic()
        for sign in (1, -1):
            file = root / f"mc{mc}_y{horizon}_sign{sign}.pt"
            if file.exists():
                result = pt(file)
                assert torch.equal(result["direction"], d.cpu())
            else:
                with torch.no_grad():
                    f = solve_bk_differentiable(
                        r,
                        n + sign * eps * d,
                        plan.config,
                        float(horizon),
                        plan.seed,
                        method=plan.method,
                    )
                bank = next(iter(plan.epochs.values())).points
                assert all(torch.equal(e.points.cpu(), bank) for e in f.replay.epochs.values())
                result = dict(
                    y=f.y.cpu(),
                    N=f.N.cpu(),
                    steps=[asdict(s) for s in f.replay.steps],
                    importance={str(k): v.fingerprint() for k, v in f.replay.epochs.items()},
                    direction=d.cpu(),
                    raw_sobol_same=True,
                )
                torch.save(result, file)
            results.append(result)
        np.savez_compressed(
            root / f"mc{mc}_y{horizon}.npz",
            r=r.cpu(),
            N0=n.cpu(),
            direction=d.cpu(),
            y=results[0]["y"],
            N_plus=results[0]["N"],
            N_minus=results[1]["N"],
            eps=eps,
        )
        for y in labels:
            case = Q / f"gradient_acceptance/{mc}/results/large_571_y{y}_mc{mc}"
            gate = read(Path(str(case) + ".json"))
            row = next(x for x in gate["directions"] if x["name"] == "random_0")
            fixed = next(e["fd"] for e in row["estimates"] if e["eps"] == eps)
            baseline = pt(Q / f"gradient_acceptance/fresh/mc{mc}_y{y}_sign0.pt")
            baseline_metrics = read(Q / f"gradient_acceptance/fresh/mc{mc}_y{y}.json")
            original = next(x for x in plan.epochs.values()).points
            assert original.dtype == d.dtype == torch.float64
            index = int(abs(results[0]["y"] - float(y)).argmin())
            fd = float(
                ((results[0]["N"][index] - results[1]["N"][index]) * weights.cpu()).sum()
                / (2 * eps)
            )
            records = []
            for result in results:
                steps = [s for s in result["steps"] if s["y"] < y - 1e-13]
                keys = {str(s["epoch"]) for s in steps}
                basekeys = {str(s["epoch"]) for s in baseline["steps"]}
                records.append(
                    dict(
                        steps_changed=materially_changed(baseline["steps"], steps),
                        importance_changed={
                            k: v for k, v in result["importance"].items() if k in keys
                        }
                        != {k: v for k, v in baseline["importance"].items() if k in basekeys},
                        steps=steps,
                    )
                )
            atomic_json(
                root / f"mc{mc}_y{y}.json",
                dict(
                    samples=mc,
                    maxy=y,
                    eps=eps,
                    direction="random_0",
                    analytic=row["analytic"],
                    fixed_MC_steps_dynamic_UV_FD=fixed,
                    fresh_FD=fd,
                    adaptation_and_RK_combined_effect=fd - fixed,
                    VJP_difference=fd - row["analytic"],
                    raw_sobol_same=True,
                    baseline_max_abs=baseline_metrics["baseline_max_abs"],
                    material_step_comparison_atol=1e-13,
                    original_tolerance_pass=abs(fd - row["analytic"])
                    <= 2e-6 + 5e-4 * abs(row["analytic"]),
                    controls=records,
                    seconds_shared_job=time.monotonic() - start,
                    limitation=(
                        "Combined adaptation/RK effect; "
                        "their individual causal terms are not isolated"
                    ),
                ),
            )
            print("MATCHED_DYNAMIC", mc, y, row["analytic"], fixed, fd, flush=True)


if __name__ == "__main__":
    run()
