"""High-budget forward only. Resume actual production RK2 from a verified common prefix."""

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from adaptive_restoration import (
    ROOT,
    START,
    H,
    R,
    atomic_json,
    audited_gauss,
    base,
    digest,
    log,
    pt,
    read,
    rel,
    saved,
)

from nlo_torch.bk import differentiable as diff
from nlo_torch.bk.evolution import _adaptive_rk2_to
from nlo_torch.bk.shared import SharedNLOState

OUT = R / "long_rapidity_validation"


def intervals(k, s):
    bounds = np.flatnonzero(np.diff(np.r_[False, s < 0, False])).reshape(-1, 2)
    return [
        dict(
            low=float(k[i]),
            high=float(k[j - 1]),
            width=float(k[j - 1] - k[i]),
            minimum=float(s[i:j].min()),
            k_min=float(k[i + np.argmin(s[i:j])]),
            count=int(j - i),
        )
        for i, j in bounds
    ]


def audit_grid(y, k, s, cfg):
    assert np.isfinite(s).all() and s.shape == (len(y), len(k))
    settings = cfg["constraints"]
    scale = np.maximum(0.01 / (1 + (k / 2) ** 2) ** 2, 1e-9)
    denominator = np.diff(np.log(k)) * np.maximum((scale[:-1] + scale[1:]) / 2, 1e-8)
    rows = []
    for yy, slice_ in zip(y, s):
        key = round(float(yy), 8)
        mask = None
        floor = settings["positive_floor"]
        if key == 0:
            mask = k > 0
        if key in (2, 4):
            mask = (k > settings["window"][0]) & (k < settings["window"][1])
        if key in (8, 10):
            mask = k >= settings["tail_min"]
        gaps = intervals(k, slice_)
        d = np.diff(slice_)
        rows.append(
            dict(
                y=key,
                minimum=float(slice_.min()),
                k_at_min=float(k[slice_.argmin()]),
                negative=int(np.sum(slice_ < 0)),
                below_floor=int(np.sum(slice_ < floor)),
                width=sum(t["width"] for t in gaps),
                intervals=gaps,
                rising=int((d > 0).sum()),
                flat=int((d == 0).sum()),
                strict=int((d / denominator + settings["monotonicity_margin"] > 0).sum()),
                original_min=None if mask is None else float(slice_[mask].min()),
                original_fail=None
                if mask is None
                else int(np.sum(slice_[mask] < (0 if key in (8, 10) else floor))),
                original_sign_fail=None
                if mask is None
                else int(np.sum(slice_[mask] < 0 if key in (8, 10) else slice_[mask] <= 0)),
            )
        )
    y2 = int(np.argmin(abs(y - 2)))
    report = base.POLICY.monotonicity_report(
        torch.from_numpy(s[[0, y2]]), torch.from_numpy(k), settings, enforced=True
    )
    return dict(
        rows=rows,
        formal_monotonicity=report,
        formal_pass_observed=bool(report["passed"] and not any(t["original_fail"] for t in rows)),
        all_positive=all(t["below_floor"] == 0 for t in rows),
        all_strict=all(t["strict"] == 0 for t in rows),
    )


def archive():
    folder = OUT / "original"
    folder.mkdir(parents=True, exist_ok=True)
    source = read(H / "input_provenance.json")
    path = next(Path(p) for p in source["files_sha256"] if p.endswith("/evolution.npz"))
    assert digest(path) == source["files_sha256"][str(path)]
    data = np.load(path)
    prior = pt(base.PREVIOUS / "cross_mc500000_seed7_initial/state.pt")
    cfg = source["source_config"]
    assert cfg["bk_settings"]["MCINTPOINTS"] == 500000 and cfg["integration_seed"] == 7
    assert (
        data["C2"] == cfg["C2"]
        and np.array_equal(prior["N0"], data["N"][0])
        and np.array_equal(prior["r"], data["r"])
    )
    k = np.loadtxt(H / "formal_momentum_grid.csv", skiprows=1, delimiter=",")
    k0 = np.load(path.parent / "spectra.npz")["k"]
    assert np.array_equal(k, k0)
    diff0 = float(np.max(abs(prior["NrY"].numpy() - data["N"][:11])))
    np.savez_compressed(folder / "trajectory.npz", r=data["r"], y=data["y"], NrY=data["N"], k=k)
    atomic_json(
        folder / "provenance.json",
        dict(
            source=str(path),
            sha256=digest(path),
            max_prefix_difference=diff0,
            MC=500000,
            seed=7,
            C2=cfg["C2"],
        ),
    )
    return audit_long(folder, source["formal_config"])


def audit_long(folder, cfg, prefix=None, *, count=11, event=log):
    if (folder / "audit.json").exists():
        return read(folder / "audit.json")
    t = time.perf_counter()
    data = np.load(folder / "trajectory.npz")
    r, y, N, k = [data[key] for key in ["r", "y", "NrY", "k"]]
    assert bool((N > 0).all()) and len(y) == 51 and abs(y[-1] - 10) < 1e-12
    arrays = []
    if prefix is not None:
        prior = np.load(prefix / "formal_spectra.npz")
        assert np.array_equal(y[:count], prior["y"][:count]) and np.array_equal(k, prior["k"])
        arrays.append([prior["Gauss24"][:count], prior["Gauss40"][:count]])
    for first in range(count if prefix else 0, len(y), 16):
        end = min(first + 16, len(y))
        sub = folder / f"slices_{first:02d}_{end - 1:02d}"
        sub.mkdir(exist_ok=True)
        arrays.append(
            audited_gauss(sub, r, torch.from_numpy(N[first:end]).log().numpy(), k, y[first:end])
        )
    a, b = [np.concatenate(x) for x in zip(*arrays)]
    np.savez_compressed(folder / "spectrum.npz", k=k, y=y, Gauss24=a, Gauss40=b)
    info = dict(
        Gauss24=audit_grid(y, k, a, cfg),
        Gauss40=audit_grid(y, k, b, cfg),
        max_difference=float(np.max(abs(a - b))),
        formal_s=time.perf_counter() - t,
    )
    atomic_json(folder / "audit.json", info)
    event("long_formal", path=rel(folder), seconds=info["formal_s"])
    return info


class TracedState(SharedNLOState):
    def set_epoch(self, y):
        self.trials.append(y)
        super().set_epoch(y)


@torch.no_grad()
def extend(run, source, label, *, seed=7, out=OUT, event=log, checkpoint=None):
    folder = out / label
    folder.mkdir(exist_ok=True)
    p = saved(source, 500000, seed)
    s = pt(p / "state.pt")
    replay = pt(p / "replay.pt")
    r = run.r
    assert (
        replay.config == run.bk
        and replay.seed == seed
        and replay.maxy >= 0.4
        and replay.method == "adaptive"
    )
    assert torch.equal(s["N0"], pt((checkpoint or source) / "accepted.pt")["N0"]) and torch.equal(s["r"], r.cpu())
    if replay.maxy >= 3:
        # The standalone Y=3 endpoint is clipped to exactly 3. Production
        # Y=10 reaches 3.0000000000000004. Share only the exact prefix to 2.8.
        assert len(s["y"]) == 1 + round(replay.maxy / run.bk.DE_SOLVER_STEP) and abs(float(s["y"][-2])-(replay.maxy-run.bk.DE_SOLVER_STEP))<1e-12
        stop=[i for i,step in enumerate(replay.steps) if step.output][-2]+1
        replay.steps=replay.steps[:stop]
        s["NrY"],s["y"]=s["NrY"][:-1],s["y"][:-1]
    count=len(s["y"])
    file = folder / "resume.pt"
    if (folder / "trajectory.npz").exists():
        assert np.array_equal(np.load(folder / "trajectory.npz")["NrY"][:count], s["NrY"].numpy())
        return audit_long(folder, run.cfg, p, count=count, event=event)
    torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    if not file.exists():
        # The historical replay omits next h. Reconstruct only the last output
        # interval with its recorded accepted steps, verifying the endpoint.
        last = [i for i, x in enumerate(replay.steps) if x.output][-2]
        n = s["NrY"][-2].cuda()
        for step in replay.steps[last + 1 :]:
            geom = replay.epochs[step.epoch].prepared.cuda()

            def rhs(x):
                return diff.derivative_components(r, x, replay.config, geom)[3]

            full, n = diff._adaptive_trial(n, step.h, rhs)
        assert torch.equal(n.clamp(0, 1).cpu(), s["NrY"][-1])
        error = float(
            (
                ((n - full).abs() / 3)
                / (run.bk.DE_SOLVER_ABSERR + run.bk.DE_SOLVER_RELERR * n.abs())
            ).max()
        )
        assert error <= 1
        h = step.h * (5.0 if error == 0 else min(5.0, 0.9 * error ** (-1 / 3)))
        state = dict(
            source=rel(p),
            y=s["y"],
            N=s["NrY"],
            h=h,
            epoch=step.epoch,
            edges=replay.epochs[step.epoch].edges,
            grids={},
            intervals=[],
            recovery_seconds=time.perf_counter() - begin,
            recovered_h=h,
            recovery_steps=len(replay.steps) - last - 1,
        )
    else:
        state = pt(file)
    assert state["source"] == rel(p) and torch.equal(state["N"][:count], s["NrY"])
    shared = TracedState(
        seed=seed,
        points=replay.epochs[0].points.cuda(),
        edges=state["edges"].cuda(),
        trained_epoch=state["epoch"],
    )
    shared.prepared = shared._prepare(shared.points, shared.edges, r[1:], run.bk)
    while len(state["y"]) < 51:
        start = time.perf_counter()
        Y, N = state["y"].cuda(), state["N"].cuda()
        y = float(Y[-1])
        shared.trials = []
        n, new_y, h = _adaptive_rk2_to(
            N[-1],
            y,
            min(10.0, y + run.bk.DE_SOLVER_STEP),
            state["h"],
            r,
            Y,
            N,
            run.bk,
            seed,
            shared_state=shared,
        )
        if run.bk.FORCE_POSITIVE_N:
            n = n.clamp(0, 1)
        assert bool(torch.isfinite(n).all())
        torch.cuda.synchronize()
        accepted = np.diff(np.r_[shared.trials, new_y])
        state["intervals"].append(
            dict(
                y=new_y,
                h_next=h,
                accepted=accepted[accepted > 0].tolist(),
                rejected=int((accepted == 0).sum()),
                seconds=time.perf_counter() - start,
                peak_bytes=torch.cuda.max_memory_allocated(),
            )
        )
        state.update(
            y=torch.cat((state["y"], torch.tensor([new_y], dtype=torch.float64))),
            N=torch.cat((state["N"], n.cpu()[None, :])),
            h=h,
            edges=shared.edges.cpu(),
            epoch=shared.trained_epoch,
        )
        state["grids"][state["epoch"]] = state["edges"]
        torch.save(state, file.with_suffix(".tmp"))
        file.with_suffix(".tmp").replace(file)
        if (len(state["y"]) - 1) % 5 == 0:
            event("long_checkpoint", label=label, y=new_y, elapsed=time.perf_counter() - begin)
    np.savez_compressed(
        folder / "trajectory.npz", r=run.rn, y=state["y"].numpy(), NrY=state["N"].numpy(), k=run.kn
    )
    atomic_json(
        folder / "provenance.json",
        dict(
            source=rel(p),
            seed=seed,
            MC=500000,
            C2=run.bk.C2,
            exact_prefix_outputs=count,
            h_recovered=state["recovered_h"],
            recovery_seconds=state["recovery_seconds"],
            verified_exact_reconstructed_output=True,
            recovery_steps=state["recovery_steps"],
            intervals=state["intervals"],
        ),
    )
    return audit_long(folder, run.cfg, p, count=count, event=event)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("labels", nargs="+")
    args = parser.parse_args()
    run = None
    for label in args.labels:
        if label == "original":
            archive()
        else:
            if run is None:
                torch.set_default_dtype(torch.float64)
                torch.set_num_threads(4)
                source = read(H / "input_provenance.json")
                assert digest(H / "formal_momentum_grid.csv") == source["momentum_csv_sha256"]
                archive_data = pt(H / "final_initial.pt")
                config = pt(saved(START, 500000, 7) / "replay.pt").config
                assert (
                    config.C2 == source["C2"] == 0.77971565338098747
                    and config.MCINTPOINTS == 500000
                )
                assert np.array_equal(
                    archive_data["k"].numpy(),
                    np.loadtxt(H / "formal_momentum_grid.csv", skiprows=1, delimiter=","),
                )
                run = SimpleNamespace(
                    r=archive_data["r"].cuda(),
                    rn=archive_data["r"].numpy(),
                    kn=archive_data["k"].numpy(),
                    bk=config,
                    cfg=source["formal_config"],
                )
            src = (
                START
                if label == "step_03"
                else ROOT / read(R / "accepted_updates" / f"{label}.json")["source"]
            )
            start = time.perf_counter()
            extend(run, src, label)
            log(
                "long_run",
                label=label,
                seconds=time.perf_counter() - start,
                peak_bytes=torch.cuda.max_memory_allocated(),
            )
