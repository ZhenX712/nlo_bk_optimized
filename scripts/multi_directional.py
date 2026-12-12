"""Directional audit only. Neither the QP nor acceptance can read these estimates."""

import argparse
import time
import traceback

import numpy as np
import torch
from analyze_radial_restoration import write_csv
from multi_analysis import chain, series
from multi_rapidity import (
    CONFIGS,
    Experiment,
    M,
    atomic_json,
    base,
    event,
    focus,
    pt,
    read,
    saved,
    terms,
)

OUT = M / "analysis" / "directions"


def evaluate(run, prev, curr, idx, eps=0.02, *, out=OUT, event=event):
    """Two perturbed replays give all per-Y directional estimates with fixed RK and Sobol data."""
    d = out / f"step_{idx:02d}"
    d.mkdir(parents=True, exist_ok=True)
    if (d / "audit.json").exists():
        return read(d / "audit.json")
    z = np.load(curr / "candidate.npz")
    plan = pt(saved(prev, *CONFIGS[0]) / "replay.pt").to("cuda")
    du = np.zeros_like(z["logits_before"])
    du[z["mask"]] = z["projected"]
    assert np.array_equal(z["logits_before"] + du, z["logits"])

    def perturbed(sign):
        file = d / (("plus" if sign > 0 else "minus") + ".npz")
        if not file.exists():
            u = torch.from_numpy(z["logits_before"] + sign * eps * du).cuda()
            with torch.no_grad():
                n = torch.func.functional_call(run.model, {"logits": u})
            f, s, t = base.forward(
                run.r, n, run.bk, *CONFIGS[0], run.obj, replay=plan, gradient=False, maxy=3.0
            )
            assert torch.isfinite(s).all() and torch.isfinite(f.N).all()
            np.savez_compressed(file, y=f.y.cpu(), NrY=f.N.cpu(), spectrum=s.cpu(), eps=eps, **t)
        a = np.load(file)
        assert float(a["eps"]) == eps
        pos, total, strict, res = terms(torch.from_numpy(a["spectrum"]).cuda(), run.obj)
        fields = torch.stack((pos, torch.stack([focus(row) for row in strict]), res.max(1).values))
        return (
            fields.cpu().numpy(),
            float(total),
            float(a["forward_s"]),
            int(a["forward_peak_bytes"]),
        )

    plus, p, tp, mp = perturbed(1)
    minus, m, tm, mm = perturbed(-1)
    changes = (minus - plus) / (2 * eps)
    before, after = series(prev), series(curr)
    results = []
    for i, (a, b) in enumerate(zip(before["by_y"], after["by_y"], strict=True)):
        row = dict(step=idx, y=a["y"])
        for loss, estimate in zip(
            ("positivity", "shape", "positive_residual_max"), changes[:, i], strict=True
        ):
            row[loss + "_estimate"] = estimate
            row[loss + "_actual"] = a[loss] - b[loss]
        # Use exact independent slice adjoints when available. An inactive
        # focused hinge is locally flat. It needs no BK backward.
        for name, key in [
            (f"positive_{i:02d}", "positivity"),
            ("early" if i == 1 else f"shape_{i:02d}", "shape"),
        ]:
            file = prev / "gradients" / (name + ".npz")
            row[key + "_VJP"] = 0.0 if not a[key] else None
            if file.exists():
                row[key + "_VJP"] = float(-np.load(file)["logits"] @ du)
        results.append(row)
    write_csv(d / "slices.csv", results)
    exact = read(curr / "proposal.json")["predicted"]
    fd = (m - p) / (2 * eps)
    status = dict(
        step=idx,
        epsilon=eps,
        role="diagnostic_only",
        frozen="Sobol points, importance grids and accepted RK steps",
        dynamic="UV and branch decisions",
        joint_vjp=exact,
        joint_replay_fd=fd,
        relative_gap=abs(fd - exact) / abs(exact),
        joint_dynamic=before["joint"] - after["joint"],
        peak_bytes=max(mp, mm),
        seconds=tp + tm,
    )
    atomic_json(d / "audit.json", status)
    event("directional_audit", **status)
    return status


def main(watch):
    run = Experiment()
    while True:
        paths = chain()
        for i, p in list(paths.items())[1:]:
            evaluate(run, paths[i - 1], p, i)
        if not watch or (M / "performance/search_done").exists() or max(paths) >= 23:
            break
        time.sleep(15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    try:
        main(parser.parse_args().watch)
    except BaseException:
        event("interrupted", source="directional", error=traceback.format_exc())
        raise
