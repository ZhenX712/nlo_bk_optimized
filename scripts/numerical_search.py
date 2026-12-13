"""Experimental step-36 margin restoration using the existing metric-B QP and gate."""

import argparse
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from adjacent_spectrum import denominator, filon_adjacent
from numerical_archive import SOURCE, Q, log
from numerical_inputs import BR, SITES, D
from numerical_run import Run
from physical_amplitude import CONFIGS, ROOT, atomic_json, read, rel
from physical_search import step_metrics
from scipy.interpolate import PPoly, make_interp_spline

R32 = read(ROOT / read(BR / "accepted/step_32.json")["source"] / "design.json")["radius"]
MAX_RADIUS = read(BR / "step_34/try_00/design.json")["radius"] * 2
MAIN = Q / "branches/main"


def extrema(r, n):
    s = make_interp_spline(np.log(r), np.log(n), k=5)
    x = PPoly.from_spline(s).derivative(3).roots(extrapolate=False)
    x = x[np.isfinite(x) & (x >= np.log(1e-5)) & (x <= np.log(1e3))]
    x = x[s(x, 4) < 0]
    return x, 0.5 * s(x, 2)


class Margin(Run):
    def __init__(self):
        super().__init__()
        self.cal = dict(np.load(D / "calibration.npz"))
        np.testing.assert_array_equal(self.kn, self.cal["k"])
        self.den = denominator(self.kn)

    def probes(self, path):
        points = super().probes(path)
        if (path / "extra_log_r.npy").exists():
            return points
        x, g = extrema(self.rn, self.n.cpu().numpy())
        # Keep the original roundoff-inward rule, but also apply it at local
        # maxima of the actual current spline, including points between grid nodes.
        return np.unique(np.r_[points, x])

    def design(self, radius, dest):
        targets = self.targets("B", radius)
        n = self.n.clone().requires_grad_()
        family = self.c.families(n)
        before = family["Y0_strict_decrease"].detach().cpu().numpy()
        spread = self.cal["rounding"]
        curvature = self.cal["quadratic"] * radius**2
        reserve = 2 * (spread + curvature)
        # In the restoration stage require an increase at the tightest slope,
        # and restore at least the measured step-34 nonlinear buffer at 5713.
        if self.parent == SOURCE:
            j = int(before.argmax())
            reserve[j] = max(reserve[j], -2 * before[j])
            reserve[5713] = max(
                reserve[5713],
                -before[5713] + 2 * self.cal["quadratic"][5713] * (MAX_RADIUS / 2) ** 2,
            )
        indices = np.union1d(np.flatnonzero(before >= -2 * reserve), SITES)
        dest.mkdir(exist_ok=True, parents=True)
        x, g = extrema(self.rn, n.detach().cpu().numpy())
        np.savez_compressed(
            dest / "initial_residuals.npz",
            **{a: v.detach().cpu().numpy() for a, v in family.items()},
            gamma_log_r=self.c.gamma_x.cpu(),
            extremum_log_r=x,
            extremum_prime=g,
            uncertainty=spread,
            nonlinear=curvature,
            reserve=reserve,
        )
        details = {}
        for j in indices:
            j = int(j)
            # Only add rows more protective than the inherited half-slack target.
            bound = float(-reserve[j] - before[j])
            detail = details[j] = dict(
                k=float(self.kn[j]),
                before=float(before[j]),
                reserve=float(reserve[j]),
                measured_spread=float(spread[j]),
                estimated_nonlinearity=float(curvature[j]),
                bound=bound,
            )
            if bound >= -0.5 * before[j]:
                continue
            name = f"margin_{j}"
            diff = filon_adjacent(self.obj.plan, n[:-1], [j])[0]
            residual = diff / self.den[j] + 1e-4
            grad = torch.autograd.grad(residual, n)[0]
            if not bool(torch.isfinite(grad).all()):
                raise ArithmeticError(name)
            out = self.gradient_path(self.parent) / "gradients" / (name + ".npz")
            if not out.exists():
                np.savez_compressed(
                    out, N0=grad.cpu(), logits=(grad * self.jac).cpu(), value=float(before[j])
                )
            else:
                np.testing.assert_array_equal(grad.cpu(), np.load(out)["N0"])
            detail["direct"] = float(residual.detach())
            detail["row"] = name
            targets[name] = bound
        atomic_json(dest / "reserves.json", dict(indices=details, radius=radius, search_only=True))
        return targets

    def margins(self, path):
        z = np.load(path / "candidate.npz")
        after = (
            self.c.families(torch.from_numpy(z["N_after"]).cuda())["Y0_strict_decrease"]
            .cpu()
            .numpy()
        )
        arr = {"Filon": after}
        if (path / "initial_gauss.npz").exists():
            for key, val in np.load(path / "initial_gauss.npz").items():
                arr[key] = np.diff(val.ravel()) / self.den + 1e-4
        design = read(path / "reserves.json")["indices"]
        pred = read(path / "predictions.json")
        for j, item in design.items():
            item["after"] = {key: float(s[int(j)]) for key, s in arr.items()}
            if "row" in item:
                item["prediction"] = item["before"] - pred[item["row"]]["logits"]
                item["nonlinear_error"] = item["after"]["Filon"] - item["prediction"]
        nearest = {
            k: dict(index=int(s.argmax()), k=float(self.kn[s.argmax()]), slack=float(-s.max()))
            for k, s in arr.items()
        }
        stack = np.stack(list(arr.values()))
        risk = np.flatnonzero(stack.max(0) >= -np.maximum(1e-5, 2 * np.ptp(stack, axis=0)))
        indices = sorted(set(map(int, design)) | set(risk.tolist()))
        record = dict(rows=design, nearest=nearest, review_indices=indices)
        atomic_json(path / "margins.json", record)
        np.savez_compressed(path / "signed_after.npz", **arr)
        return record

    def compare(self, path, mc, seed):
        result = super().compare(path, mc, seed)
        for method, summary in result["methods"].items():
            rows = self.inspect(path, mc, seed)[method]["by_y"]
            if any(rows[i]["formal_fail"] for i in (0, 10)) or any(
                rows[i]["strict_decrease_violations"] for i in range(6)
            ):
                summary["reasons"].append("short formal window or Y<=1.0 shape")
                summary["passed"] = result["passed"] = False
        return result

    def step(self, index, parent, nominal):
        ticket = MAIN / "accepted" / f"step_{index:02d}.json"
        ticket.parent.mkdir(exist_ok=True, parents=True)
        if ticket.exists():
            row = read(ticket)
            assert row["parent"] == rel(parent)
            return row
        t = time.perf_counter()
        self.set_parent(parent)
        self.local_vjps(parent)
        log("support_ready", parent=rel(parent), index=index)
        radius = min(nominal, MAX_RADIUS)
        root = MAIN / f"step_{index:02d}"
        for i in range(7):
            path = root / f"try_{i:02d}"
            rejected = path / "rejection.json"
            if rejected.exists():
                radius = read(rejected)["retry_radius"]
                continue
            if radius < R32 / 4:
                break
            targets = self.design(radius, path)
            log("proposal", path=rel(path), radius=radius, targets=targets)
            prop = self.project(path, radius, 1.0, metric="B", reference=targets)
            retry = radius / 2
            reason = prop.get("reason", "initial constraints")
            if "predicted" in prop:
                trust = step_metrics(path, "B", radius, {})
                margins = self.margins(path)
                if prop.get("extrema", {}).get("violations", 0):
                    reason = "off-grid gamma prime"
                    if i < 2:
                        retry = radius
                elif not trust["within_limits"]:
                    reason = "trust limit"
                elif not prop["passed"]:
                    reason = str(prop.get("formal_initial", {}).get("failures", prop["errors"]))
                elif prop["predicted"] <= 100 * read(SOURCE / "acceptance.json")["actual"]:
                    reason = "insufficient effect relative to step 36"
                else:
                    start = time.perf_counter()
                    subprocess.run(
                        [
                            sys.executable,
                            str(Path(__file__).with_name("numerical_local.py")),
                            str(path),
                        ],
                        check=True,
                    )
                    veto = [
                        j
                        for j, x in read(path / "precision/verdict.json").items()
                        if x["status"] != "decreasing"
                    ]
                    log(
                        "precision_veto_check",
                        path=rel(path),
                        veto=veto,
                        seconds=time.perf_counter() - start,
                        sites=len(margins["review_indices"]),
                    )
                    if veto:
                        reason = "local MP disagreement or unresolved"
                    else:
                        v = self.check(path)
                        if v["status"] == "cross_validated":
                            return self.accept("main", index, path, time.perf_counter() - t)
                        reason = "dynamic or independent audit"
                        self.graph = None
            failure = dict(
                path=rel(path), reason=reason, status="rejected", retry_radius=retry, radius=radius
            )
            atomic_json(rejected, failure)
            log("rejected", **failure)
            radius = retry
        log("local_stop", index=index, parent=rel(parent), next_radius=radius)
        return None


def main(through):
    assert 37 <= through <= 41
    run = Margin()
    parent = SOURCE
    radius = R32
    for idx in range(37, through + 1):
        row = run.step(idx, parent, radius)
        if row is None:
            break
        parent = ROOT / row["source"]
        radius = row["next_radius"]
        if all(run.inspect(parent, *c)["Filon"]["all_positive"] for c in CONFIGS):
            break
    log("chain_end", source=rel(parent))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--through", type=int, default=41)
    try:
        main(parser.parse_args().through)
    except BaseException:
        log("interruption", task="main", error=traceback.format_exc())
        raise
