"""Use measured nonlinear error to strengthen one initial slope in the projection."""

import shutil
import time

import numpy as np
import torch
from physical_amplitude import ROOT, P, atomic_json, log, read, rel
from physical_search import Branch, step_metrics

OUT = P / "diagnostics/inward"
FAILED = P / "branches/selected/step_34"
SITE = 5713


def observed():
    records = []
    for f in sorted(FAILED.glob("try_*/mc100000_seed7/formal_spectra.npz")):
        p = f.parents[1]
        early = np.load(p / "initial_gauss.npz")
        complete = np.load(f)
        k = complete["k"]
        scale = np.maximum(0.01 / (1 + (k / 2) ** 2) ** 2, 1e-9)
        denominator = np.diff(np.log(k))[SITE] * max((scale[SITE] + scale[SITE + 1]) * 0.5, 1e-8)
        for method in ("Gauss24", "Gauss40"):
            a, b = early[method].reshape(-1), complete[method][0]
            records.append(
                dict(
                    source=rel(p),
                    method=method,
                    denominator=float(denominator),
                    difference=(b - a)[SITE : SITE + 2].tolist(),
                    change_in_slope=float(np.diff((b - a)[SITE : SITE + 2])[0] / denominator),
                    signed_full=read(f.parent / "audit.json")[method]["by_y"][0]["slope_max"],
                )
            )
    return records


class Inward(Branch):
    def gradient_path(self, path):
        return self.support_dir if hasattr(self, "support_dir") else super().gradient_path(path)

    def prepare(self, path, root):
        self.set_parent(path)
        self.support_dir = root
        dest = root / "gradients"
        dest.mkdir(parents=True, exist_ok=True)
        for f in (path / "gradients").glob("*"):
            if root != path and f.is_file() and f.suffix in (".npz", ".json"):
                shutil.copyfile(f, dest / f.name)
        state = self.n.clone().requires_grad_()
        residual = self.c.families(state)["Y0_strict_decrease"][SITE]
        g = torch.autograd.grad(residual, state)[0]
        assert torch.isfinite(g).all() and residual.detach() <= 0
        np.savez_compressed(
            dest / "inward_5713.npz",
            N0=g.cpu(),
            logits=(g * self.jac).cpu(),
            value=float(residual.detach()),
        )
        # Use the actual measured excess from the first nonlinear failure,
        # and the observed discrepancy between the two Gauss batch shapes.
        first = read(P / "diagnostics/qp_failures/selected/step_34/try_00/audit.json")
        err = next(x["residual"] for x in first["strict_sites"] if x["j"] == SITE)
        spread = max(abs(x["change_in_slope"]) for x in observed())
        self.reserve = 2 * max(err, spread)
        atomic_json(
            root / "design_inward.json",
            dict(
                source=rel(path),
                index=SITE,
                k=float(self.kn[SITE]),
                reserve=self.reserve,
                observed_excess=err,
                spread=spread,
                initial=float(residual.detach()),
                initial_spectrum_only=True,
                measured_pairs=observed(),
            ),
        )

    def targets(self, metric, radius, extra=()):
        result = super().targets(metric, radius, extra)
        result["inward_5713"] = -self.reserve
        return result


if __name__ == "__main__":
    t = time.perf_counter()
    run = Inward()
    spec = read(FAILED / "try_00/design.json")
    run.prepare(ROOT / spec["parent"], OUT / "step_33")
    trial = OUT / "step_33" / "probe"
    radius = spec["radius"]
    targets = run.targets("B", radius)
    assert {k: v for k, v in targets.items() if k != "inward_5713"} == spec["targets"]
    proposal = run.project(trial, radius, 1.0, metric="B", reference=targets)
    if "predicted" in proposal:
        step_metrics(trial, "B", radius, {})
    atomic_json(
        OUT / "probe.json",
        dict(
            diagnostic_only=True,
            passed_initial=proposal["passed"],
            predicted=proposal.get("predicted"),
            source=rel(trial),
            stage="initial",
            seconds=time.perf_counter() - t,
        ),
    )
    log("inward_diagnostic", **read(OUT / "probe.json"))
    if read(OUT / "probe.json")["passed_initial"] and read(trial / "trust.json")["within_limits"]:
        t = time.perf_counter()
        validation = run.check(trial)
        result = dict(
            diagnostic_only=True,
            included_in_accepted_chain=False,
            status=validation["status"],
            actual={k: a["actual"] for k, a in validation["checks"].items()},
            dynamic_work_s=time.perf_counter() - t,
        )
        atomic_json(OUT / "dynamic.json", result)
        log("inward_dynamic", **result)
