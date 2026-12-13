"""Recovery, source verification and support VJPs. Originals are read-only."""

import argparse
import shutil
import time
import traceback
from dataclasses import replace

import numpy as np
import torch
from numerical_archive import PROBE, SOURCE, Q, log, verify
from physical_amplitude import (
    CONFIGS,
    METHODS,
    ROOT,
    H,
    atomic_json,
    audit,
    base,
    digest,
    pt,
    read,
    rel,
    saved,
    spectrum,
)
from physical_search import Branch
from verify_constrained_candidates import gamma_extrema_audit

INDEPENDENT = Q / "independent399"
SUPPORT = Q / "support36"


class Run(Branch):
    result_root = Q
    log_event = staticmethod(log)

    def __init__(self):
        self.r, self.original, self.k, self.bk, self.cfg, self.obj, self.model = base.setup(H)
        self.rn = self.r.cpu().numpy()
        self.kn = self.k.cpu().numpy()
        self.c = base.InitialConstraints(self.r, self.original, self.obj)
        self.graph = None
        assert self.bk.C2 == 0.77971565338098747 and len(self.r) == 571 and len(self.k) == 8002
        assert int(self.model.active.sum()) == 566

    def gradient_path(self, path):
        return SUPPORT if path == SOURCE else path

    def confirm(self, path):
        proposal = read(path / "proposal.json")
        assert proposal["passed"] and proposal["audit"]["passed"] and proposal["extrema"]["passed"]
        assert (
            not proposal["formal_initial"]["failures"]
            and read(path / "trust.json")["within_limits"]
        )
        z = np.load(path / "candidate.npz")
        n = torch.from_numpy(z["N_after"]).cuda()
        assert self.c.audit(n)["passed"] and gamma_extrema_audit(self.r, n) == proposal["extrema"]
        checks = {}
        for mc, seed in CONFIGS:
            folder = saved(path, mc, seed)
            state = pt(folder / "state.pt")
            replay = pt(folder / "replay.pt")
            assert (
                replay.config == replace(self.bk, MCINTPOINTS=mc)
                and replay.seed == seed
                and replay.maxy == 3.0
            )
            assert replay.method == "adaptive" and torch.equal(n.cpu(), state["NrY"][0])
            for method in METHODS:
                x = spectrum(path, mc, seed, method)
                got = audit(torch.from_numpy(x).cuda(), state["y"].cuda(), self.obj)
                assert got == read(folder / "audit.json")[method]
                checks[folder.name + "_" + method] = {
                    k: got[k]
                    for k in ("joint", "negative_points", "maximum", "integral_logk", "worst")
                }
        log("original_verified", source=rel(path), methods=len(checks))
        return checks

    def restore36(self):
        verify()
        self.set_parent(SOURCE)
        confirm = self.confirm(SOURCE)
        dest = SUPPORT / "gradients"
        dest.mkdir(exist_ok=True, parents=True)
        for f in (SOURCE / "gradients").glob("*.npz"):
            if not (dest / f.name).exists():
                shutil.copy2(f, dest)
            assert digest(f) == digest(dest / f.name)
        atomic_json(SUPPORT / "verified.json", confirm)
        self.local_vjps(SOURCE)

    def independent(self):
        start = time.perf_counter()
        path = INDEPENDENT
        checks = self.confirm(PROBE)
        if not path.exists():
            shutil.copytree(PROBE, path)
            (path / "validation.json").rename(path / "historical_validation.json")
        old = read(PROBE / "validation.json")
        assert old["status"] == "cross_validated"
        self.set_parent(ROOT / old["parent"])
        assert rel(self.parent) == read(path / "proposal.json")["parent"]
        v = self.check(path)
        for key, control in old["checks"].items():
            assert v["checks"][key] == dict(
                control, after=rel(path / control["after"].split("/")[-1])
            )
        atomic_json(
            path / "verified.json",
            dict(
                source=rel(PROBE),
                checks=checks,
                mainline=False,
                sha256={
                    str(f.relative_to(PROBE)): digest(f)
                    for f in sorted(PROBE.rglob("*"))
                    if f.is_file()
                },
            ),
        )
        branch = "control399"
        (Q / "branches" / branch / "accepted").mkdir(exist_ok=True, parents=True)
        if not (path / "acceptance.json").exists():
            self.accept(branch, 34, path, time.perf_counter() - start)
        self.set_parent(path)
        log("independent_checkpoint_ready", source=rel(path), mainline=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["prepare", "independent"])
    args = parser.parse_args()
    try:
        run = Run()
        if args.task == "prepare":
            run.restore36()
        else:
            run.independent()
    except BaseException:
        log("interruption", task=args.task, error=traceback.format_exc())
        raise
