"""Independent full-grid physical-amplitude and logits continuations from step 23."""

import json
import shutil
import time
import traceback
from dataclasses import replace

import numpy as np
import torch
from multi_rapidity import (
    CONFIGS,
    ROOT,
    H,
    M,
    atomic_json,
    audit,
    base,
    digest,
    pt,
    read,
    rel,
    saved,
)
from multi_rapidity_search import Search
from verify_constrained_candidates import gamma_extrema_audit

P = ROOT / "results/physical_amplitude_restoration"
ORIGIN = read(M / "accepted_updates/step_23.json")
START = ROOT / ORIGIN["source"]
BASE = P / "baseline"
METHODS = ("Filon", "Gauss24", "Gauss40")
# Actual locations of new slopes in the previous independent long-trajectory audit.
SITES = sorted(
    {
        (round(v["y"] * 5), v["index"])
        for v in read(M / "long_rapidity_validation/new_violations.json")
        if v["kind"] == "rising"
    }
)
PRIOR_B = ROOT / read(M / "metric/design.json")["groups"]["B"]["selected"]
B_SAFE = read(PRIOR_B / "proposal.json")
ABS = read(M / "metric/design.json")["common_absolute_L2_cap"]
assert read(PRIOR_B / "validation.json")["status"] == "cross_validated"


def log(name, **kw):
    (P / "performance").mkdir(parents=True, exist_ok=True)
    entry = dict(t=time.time(), event=name, **kw)
    print(json.dumps(entry, allow_nan=False), flush=True)
    with (P / "performance/events.jsonl").open("a") as f:
        f.write(json.dumps(entry, allow_nan=False) + "\n")


def spectrum(path, mc, seed, method):
    folder = saved(path, mc, seed)
    return (
        np.load(folder / "state.npz")["spectrum"]
        if method == "Filon"
        else np.load(folder / "formal_spectra.npz")[method]
    )


class Trial(Search):
    result_root = P
    extra_source = START
    log_event = staticmethod(log)

    def gradient_path(self, path):
        return BASE if path == START else path

    def __init__(self):
        for name in (
            "analysis",
            "performance",
            "baseline/gradients",
            "initial_gauss_cache",
            "branches",
            "long_rapidity_validation",
        ):
            (P / name).mkdir(parents=True, exist_ok=True)
        self.r, self.original, self.k, self.bk, self.cfg, self.obj, self.model = base.setup(H)
        self.rn = self.r.cpu().numpy()
        self.kn = self.k.cpu().numpy()
        self.c = base.InitialConstraints(self.r, self.original, self.obj)
        self.graph = None
        self.set_parent(START)
        assert ORIGIN["index"] == 23 and ORIGIN["status"] == "accepted" and self.audit["passed"]
        self.historical_qp = pt(START / "qp.pt")
        self.checkpoint = pt(START / "accepted.pt")
        state = self.checkpoint
        assert state["C2"] == self.bk.C2 == 0.77971565338098747 and state["maxy"] == 3.0
        for name, value in [
            ("N0", self.n),
            ("logits", self.z),
            ("k", self.k),
            ("r", self.r),
            ("gradient_N0", self.gn),
            ("gradient_logits", self.gz),
        ]:
            assert torch.equal(state[name], value.cpu()) and value.dtype == torch.float64
        assert read(START / "qp.json")["radius"] == ORIGIN["radius"]
        assert gamma_extrema_audit(self.r, self.n)["passed"]
        for key in ["joint", "early_guard"]:
            src = START / "gradients" / (key + ".npz")
            dest = BASE / "gradients" / src.name
            if not dest.exists():
                shutil.copyfile(src, dest)
            assert digest(src) == digest(dest)
        log(
            "restored_23",
            source=rel(START),
            gradient=float(self.gn.norm()),
            qp=list(self.historical_qp),
        )

    def confirm(self):
        t = time.perf_counter()
        files = read(START / "checkpoint.json")["sha256"]
        for path, checksum in files.items():
            assert digest(ROOT / path) == checksum
        records = {}
        for mc, seed in CONFIGS:
            folder = saved(START, mc, seed)
            plan = pt(folder / "replay.pt")
            state = pt(folder / "state.pt")
            assert (
                plan.config == replace(self.bk, MCINTPOINTS=mc)
                and plan.maxy == 3.0
                and plan.seed == seed
            )
            assert plan.method == "adaptive" and torch.equal(state["N0"], self.n.cpu())
            assert torch.equal(state["NrY"][0], self.n.cpu())
            assert read(folder / "record.json")["replay"] == json.loads(json.dumps(plan.metadata()))
            if (mc, seed) == CONFIGS[0]:
                assert all(
                    torch.equal(state[x], self.checkpoint[x]) for x in ("NrY", "y", "spectrum")
                )
            checked = records[folder.name] = {}
            for method in METHODS:
                arr = spectrum(START, mc, seed, method)
                if method == "Filon":
                    assert np.array_equal(arr, state["spectrum"])
                result = audit(torch.from_numpy(arr).cuda(), state["y"].cuda(), self.obj)
                old = read(folder / "audit.json")[method]
                assert result == old
                checked[method] = result
        assert records["mc100000_seed59"]["Filon"]["by_y"][15]["negative_points"] == 49
        atomic_json(
            BASE / "confirmation.json",
            dict(
                experimental=True,
                source=rel(START),
                configs=records,
                checksums=files,
                checkpoint=digest(START / "accepted.pt"),
                qp=digest(START / "qp.pt"),
                original=ORIGIN,
                C2=self.bk.C2,
                limits=dict(
                    absolute=ABS,
                    safe_relative=B_SAFE["relative_L2"],
                    safe_relative_max=B_SAFE["relative_Linf"],
                ),
                sites=SITES,
                time_s=time.perf_counter() - t,
            ),
        )
        log("confirmed", sites=SITES, configs=len(records), method_count=len(METHODS))

    def local_vjps(self, path):
        # One primary tangent for each small cluster of adjacent signed slopes.
        # The nonlinear audit checks ALL intervals at ALL four configurations.
        dest = self.gradient_path(path)
        if (dest / "gradients/shape_rows.json").exists():
            return
        n, f, s = self.graph_for(path)
        assert torch.equal(n.detach(), self.n)
        sl = base.strict_slope_residuals(s, self.obj)
        all_slopes = torch.stack(
            [
                base.strict_slope_residuals(
                    torch.from_numpy(spectrum(path, m, seed, "Filon")).cuda(), self.obj
                )
                for m, seed in CONFIGS
            ]
        )
        records = []
        for i in (5, 6, 7):
            sites = [j for iy, j in SITES if iy == i]
            if not sites:
                maxima = all_slopes[:, i].max(dim=1)
                j = int(maxima.indices[maxima.values.argmax()])
            else:
                j = min(sites)
            key = f"low_{i:02d}_{j}"
            self.vjp(dest, n, f, s, key, sl[i, j], i)
            records.append(
                dict(
                    name=key,
                    i=i,
                    j=j,
                    k=float(self.k[j]),
                    sites=sites or [j],
                    residuals=all_slopes[:, i, sites or [j]].cpu().tolist(),
                )
            )
        atomic_json(dest / "gradients/shape_rows.json", records)


if __name__ == "__main__":
    try:
        run = Trial()
        run.confirm()
        run.local_vjps(START)
        log("ready")
    except BaseException:
        log("interruption", error=traceback.format_exc())
        raise
