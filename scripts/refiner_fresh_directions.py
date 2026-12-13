"""Fresh dynamic directional checks, separate from the unchanged historical replay gate."""

import time

import torch
from physical_amplitude import atomic_json, pt
from refiner_archive import Q

from nlo_torch.bk.differentiable import solve_bk_differentiable

if __name__ == "__main__":
    import fcntl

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
            start = time.monotonic()
            with torch.no_grad():
                for sign in (0, -1, 1):
                    result = solve_bk_differentiable(
                        r, n + sign * eps * d, plan.config, float(y), plan.seed
                    )
                    values.append(float((result.N[-1] * weight).sum()))
                    steps.append(
                        result.replay.metadata()["steps"]
                        if "steps" in result.replay.metadata()
                        else len(result.replay.steps)
                    )
                    importance.append(
                        {str(k): e.fingerprint() for k, e in result.replay.epochs.items()}
                    )
            analytic = float(g @ d)
            fd = (values[2] - values[1]) / (2 * eps)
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
                    actual_negative_gradient_improvement=values[0] - values[2],
                    steps=steps,
                    importance=importance,
                    seconds=time.monotonic() - start,
                    active_loss_switches=0,
                    limitation=(
                        "Fresh adaptive/importance decisions are recomputed, not differentiated"
                    ),
                ),
            )
            print("FRESH", mc, y, analytic, fd, values[0] - values[2], flush=True)
