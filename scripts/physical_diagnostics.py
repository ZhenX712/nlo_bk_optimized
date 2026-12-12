"""Replay checks, seed sensitivity, damping and finite BK response. All read-only on the search."""

import argparse
import time
import traceback

import numpy as np
import torch
from multi_directional import evaluate
from multi_rapidity import terms
from physical_amplitude import (
    BASE,
    CONFIGS,
    ROOT,
    START,
    P,
    Trial,
    atomic_json,
    base,
    log,
    pt,
    read,
    rel,
    saved,
)
from physical_search import Branch, step_metrics
from restoration_response import fourier, kernel, trajectory

from nlo_torch.bk.frozen_mask_diagnostics import capture_stages, replay_stages

D = P / "diagnostics"


def source(name, idx):
    row = read(P / "branches" / name / "accepted" / f"step_{idx:02d}.json")
    assert row["status"] == "accepted"
    return ROOT / row["parent"], ROOT / row["source"]


def cosine(x, y):
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))


def seed59(run):
    d = D / "seed59"
    d.mkdir(exist_ok=True, parents=True)
    parent = saved(START, 100000, 59)
    plan = pt(parent / "replay.pt").to("cuda")
    data = pt(parent / "state.pt")
    n = run.n.clone().requires_grad_()
    f, s, t = base.forward(
        run.r, n, run.bk, 100000, 59, run.obj, replay=plan, gradient=True, maxy=3.0
    )
    assert torch.equal(data["NrY"], f.N.detach().cpu()) and torch.equal(
        data["spectrum"], s.detach().cpu()
    )
    log("seed59_replay", **t)
    _, joint, sl, _ = terms(s, run.obj)
    run.vjp(d, n, f, s, "joint", joint)
    # Compare the very same signed rows even when the active maximum has moved.
    for j in (4577, 4594):
        run.vjp(d, n, f, s, f"flank_{j}", sl[1, j], 1)
    run.vjp(d, n, f, s, "low_05_4672", sl[5, 4672], 5)
    result = {}
    for key in ("joint", "flank_4577", "flank_4594", "low_05_4672"):
        a, b = [np.load(root / "gradients" / (key + ".npz")) for root in (BASE, d)]
        row = result[key] = dict(
            cosines={k: cosine(a[k], b[k]) for k in ("N0", "logits")},
            values=[float(x["value"]) for x in (a, b)],
            predictions={},
        )
        for name in ("A", "B"):
            for i, p in enumerate(
                sorted((P / "branches" / name / "step_24").glob("try_*/mc100000_seed59/audit.json"))
            ):
                folder = p.parents[1]
                z = np.load(folder / "candidate.npz")
                row["predictions"][rel(folder)] = [
                    float(-x["logits"][z["mask"]] @ z["projected"]) for x in (a, b)
                ]
    atomic_json(d / "response.json", result)


def frozen(run, prev, curr, folder, eps, exact):
    z = np.load(curr / "candidate.npz")
    data = pt(saved(prev, *CONFIGS[0]) / "state.pt")
    plan = pt(saved(prev, *CONFIGS[0]) / "replay.pt").to("cuda")
    bank = folder / "masks"
    old = run.n.detach()
    ys, index = capture_stages(run.r, old, plan, bank)
    assert torch.equal(ys.cpu(), data["NrY"])
    atomic_json(folder / "captured.json", index)
    du = np.zeros_like(z["logits_before"])
    du[z["mask"]] = z["projected"]
    report = {}
    for mode in (False, True):
        y, flags = replay_stages(run.r, old, plan, bank, freeze_other=mode)
        assert torch.equal(y, ys)
        vals = []
        changes = []
        for sign in (-1, 1):
            u = torch.from_numpy(z["logits_before"] + sign * eps * du).cuda()
            n = torch.func.functional_call(run.model, {"logits": u})
            state, records = replay_stages(run.r, n, plan, bank, freeze_other=mode)
            vals.append(float(terms(run.obj.spectra(state), run.obj)[1]))
            changes.append(records)
        pred = (vals[0] - vals[1]) / (2 * eps)
        report["all" if mode else "UV"] = dict(
            values=vals, estimate=pred, gap=abs(pred - exact) / abs(exact), changes=changes
        )
        atomic_json(folder / "frozen.json", report)


def directional(run, name, idx, epsilon, *, replay_only=False):
    prev, curr = source(name, idx)
    run.set_parent(prev)
    out = D / "directions" / name / str(epsilon)
    row = evaluate(run, prev, curr, idx, eps=epsilon, out=out, event=log)
    folder = out / f"step_{idx:02d}"
    if not replay_only and row["relative_gap"] > 1e-6 and not (folder / "frozen.json").exists():
        with torch.no_grad():
            frozen(run, prev, curr, folder, epsilon, row["joint_vjp"])


def damping(run):
    prev, curr = source("B", 24)
    spec = read(curr / "design.json")
    assert run.parent == prev == START
    z = np.load(curr / "physical.npz")
    results = {}
    for w in (5e-4, 2e-3):
        folder = D / "damping" / str(w)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "extra_log_r.npy", np.load(curr / "extra_log_r.npy"))
        p = run.project(
            folder, spec["radius"], 1.0, metric="B", damping=w, reference=spec["targets"]
        )
        row = results[str(w)] = dict(
            proposal=rel(folder), diagnostic_only=True, passed_initial=p["passed"]
        )
        if "predicted" in p:
            metrics = step_metrics(folder, "B", spec["radius"], {})
            candidate = np.load(folder / "physical.npz")
            row.update(
                predicted=p["predicted"],
                condition=metrics["coordinate_condition"],
                cosines={
                    k: cosine(z[k], candidate[k]) for k in ("raw_linear_N", "delta_N", "du", "Jdu")
                },
            )
        atomic_json(folder.parent / "comparison.json", results)


def mechanism(run, name, idx):
    parent, curr = source(name, idx)
    run.set_parent(parent)
    before, after = [pt(saved(p, *CONFIGS[0]) / "state.pt") for p in (parent, curr)]
    i = int(before["spectrum"].min(-1).values.argmin())
    label = f"{name}_{idx:02d}"
    out = D / "mechanism"
    trajectory(label, before, after, root=out)
    focus = [
        {k: v[: i + 1] for k, v in a.items() if k in ("NrY", "spectrum", "y")}
        for a in (before, after)
    ]
    fourier(run, label, *focus, root=out)
    kernel(run, label, parent, before, after, root=out, indices=(0, 1, i))
    atomic_json(
        out / (label + ".json"),
        dict(before=rel(parent), after=rel(curr), slice=i, y=float(before["y"][i])),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("direction", "seed", "mechanism", "damping"))
    parser.add_argument("branch", nargs="?", default="B")
    parser.add_argument("index", type=int, nargs="?", default=24)
    parser.add_argument("--eps", type=float, default=0.02)
    parser.add_argument(
        "--replay-only", action="store_true", help="Skip extra mask capture for the epsilon sweep."
    )
    args = parser.parse_args()
    t = time.perf_counter()
    try:
        if args.mode == "seed":
            seed59(Trial())
        if args.mode == "damping":
            damping(Branch())
        if args.mode == "direction":
            directional(Trial(), args.branch, args.index, args.eps, replay_only=args.replay_only)
        if args.mode == "mechanism":
            mechanism(Trial(), args.branch, args.index)
        log(
            "diagnostic_complete",
            **vars(args),
            seconds=time.perf_counter() - t,
            peak_bytes=torch.cuda.max_memory_allocated(),
        )
    except BaseException:
        log(
            "diagnostic_failed",
            **vars(args),
            seconds=time.perf_counter() - t,
            error=traceback.format_exc(),
        )
        raise
