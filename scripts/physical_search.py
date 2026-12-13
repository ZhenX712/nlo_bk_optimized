"""Run comparable full-grid branches and persist every accepted or failed proposal."""

import argparse
import time
import traceback

import numpy as np
import torch
from multi_rapidity import ad
from physical_amplitude import (
    ABS,
    BASE,
    CONFIGS,
    ORIGIN,
    ROOT,
    SITES,
    START,
    M,
    P,
    Trial,
    atomic_json,
    base,
    log,
    pt,
    read,
    rel,
    saved,
    spectrum,
)
from verify_constrained_candidates import gamma_extrema_audit

HISTORY = [
    read(ROOT / read(f)["source"] / "proposal.json")
    for f in sorted((M / "accepted_updates").glob("*.json"))
]
REL = {k: max(a[k] for a in HISTORY) for k in ("relative_L2", "relative_Linf")}
NOMINAL = {"A": ORIGIN["next_radius"], "B": ABS}
BRANCHES = {
    "A": "A",
    "B": "B",
    "B_relative": "B",
    "B_adaptive": "B",
    "A_relative": "A",
    "A_adaptive": "A",
}


def caps(branch):
    if branch == "selected":
        return read(P / "selection.json")["safety_limits"]
    if branch.endswith("_adaptive"):
        return {}
    return {"delta_N_L2": ABS, **(REL if branch.endswith("_relative") else {})}


def check_limits(metrics, radius, metric, limits):
    ratios = {name: float(metrics[name] / limit) for name, limit in limits.items()}
    ratios["trust"] = metrics["du_L2" if metric == "A" else "delta_N_L2"] / radius
    if metric == "B":
        ratios["linear_amplitude"] = metrics["Jdu_L2"] / radius
    return ratios


def step_metrics(folder, metric, radius, limits, *, expected_dimension=566):
    z = np.load(folder / "candidate.npz")
    mask = z["mask"]
    before = z["N_before"]
    after = z["N_after"]
    du = z["projected"]
    assert np.array_equal(before[~mask], after[~mask]) and int(mask.sum()) == expected_dimension
    jac = z["jacobian"][mask]
    change = after - before
    relative = change / before
    jdu = jac * du
    scale = np.ones_like(jac) if metric == "A" else z["scale"][mask]
    w = 1 / scale
    raw = z["raw"]
    g = z["gradient_logits"][mask] * scale
    np.testing.assert_allclose(raw / scale, -radius * g / np.linalg.norm(g), rtol=1e-12, atol=1e-26)
    assert (jac > 0).all() and np.isfinite(w).all()
    metrics = dict(
        metric=metric,
        radius=radius,
        limits=limits,
        damping=0.0 if metric == "A" else read(folder / "design.json")["damping"],
        coordinate_condition=float(np.max(w) / np.min(w)),
        quadratic_condition=float((np.max(w) / np.min(w)) ** 2),
        unregularized_J_condition=float(jac.max() / jac.min()),
        model_occupancy=float(np.linalg.norm(w * du) / radius),
        actual_occupancy=float(np.linalg.norm(change if metric == "B" else du) / radius),
        damping_fraction=float(1.0 - (np.linalg.norm(jdu) / np.linalg.norm(w * du)) ** 2)
        if metric == "B"
        else 0.0,
    )
    dlog = np.log1p(relative)
    for key, v in dict(du=du, Jdu=jdu, delta_N=change, relative=relative, delta_log_N=dlog).items():
        metrics[key + "_L2"] = float(np.linalg.norm(v))
        metrics[key + "_Linf"] = float(np.max(np.abs(v)))
    metrics["ratios"] = check_limits(metrics, radius, metric, limits)
    metrics["within_limits"] = max(metrics["ratios"].values()) <= 1.0
    np.savez_compressed(
        folder / "physical.npz",
        du=du,
        Jdu=jdu,
        delta_N=change,
        relative=relative,
        delta_log_N=dlog,
        W=w,
        raw_logit_gradient=z["gradient_logits"][mask],
        metric_gradient=g,
        raw_linear_N=jac * raw,
        mask=mask,
        r=z["r"],
    )
    atomic_json(folder / "trust.json", metrics)
    return metrics


def shape_checks(before, after, sl0, sl1):
    reasons = []
    summary = []
    # Enforce no new rising or below-margin interval for every Y through 1.4.
    for i in range(1, 8):
        a, b = before["by_y"][i], after["by_y"][i]
        if (
            a["strict_decrease_violations"] > 0
            and b["strict_decrease_violations"] > 0
            and (b["shape"] >= a["shape"] or b["slope_max"] >= a["slope_max"])
        ):
            reasons.append(f"shape restoration Y={i / 5}")
    for i, j in SITES:
        a, b = float(sl0[i, j]), float(sl1[i, j])
        summary.append(dict(y=i / 5, index=j, before=a, after=b))
        if a > 0 and b >= a:
            reasons.append(f"local restoration Y={i / 5} index={j}")
    return reasons, summary


class Branch(Trial):
    def local_vjps(self, path):
        from physical_edges import flanks

        super().local_vjps(path)
        flanks(self, path)

    def probes(self, path):
        if (path / "extra_log_r.npy").exists():
            return np.load(path / "extra_log_r.npy")
        inherited = np.load(self.parent / "extra_log_r.npy")
        # Extra probes are numerical separators only. Keep the same quintic
        # certificate and original extrema test for every protocol.
        if self.parent == START and path.parents[1].name.endswith("_relative"):
            matched = P / "branches" / path.parents[1].name[0] / "accepted" / "step_24.json"
            if matched.exists():
                inherited = np.load(ROOT / read(matched)["source"] / "extra_log_r.npy")
        peaks = []
        failed = []
        for file in sorted(path.parent.glob("try_*/proposal.json")):
            row = read(file)
            if row.get("extrema", {}).get("violations", 0):
                z = np.load(file.parent / "candidate.npz")
                observed = gamma_extrema_audit(
                    torch.from_numpy(z["r"]), torch.from_numpy(z["N_after"]), failed_log_r=peaks
                )
                assert observed == row["extrema"]
                failed.append(rel(file))
        if not peaks:
            return inherited
        # Same exchange strategy as the previous adaptive continuation. Separate
        # every violating extremum before shrinking the trust region again.
        extra = np.add.outer(peaks, np.linspace(-0.002, 0.002, 101)).ravel()
        x = np.unique(np.r_[inherited, extra])
        atomic_json(path / "exchange.json", dict(failed=failed, peaks_r=np.exp(peaks).tolist()))
        return x[(x >= np.log(1e-5)) & (x <= np.log(1e3))]

    def compare(self, path, mc, seed):
        c = super().compare(path, mc, seed)
        margin = self.cfg["constraints"]["monotonicity_margin"]
        for method, row in c["methods"].items():
            before, after = [self.inspect(d, mc, seed)[method] for d in (self.parent, path)]
            slopes = []
            for d in (self.parent, path):
                t = torch.from_numpy(spectrum(d, mc, seed, method)[:8]).cuda()
                slopes.append(base.strict_slope_residuals(t, self.obj).cpu().numpy())
            a, b = slopes
            additions, sites = shape_checks(before, after, a, b)
            for key, cut in (("strict", 0.0), ("rising", margin)):
                bad = np.argwhere((a <= cut) & (b > cut)).tolist()
                row["support"]["new_through_1.4_" + key] = bad
                if bad:
                    additions.append(f"new {key} through Y=1.4")
            row["local_sites"] = sites
            row["reasons"].extend(additions)
            row["passed"] = not row["reasons"]
            c["passed"] &= row["passed"]
        return c

    def targets(self, metric, radius, extra=()):
        d = self.gradient_path(self.parent) / "gradients"
        factor = min(1.0, radius / NOMINAL[metric])
        tangents = {"early_guard": -0.001 * factor}
        for item in read(d / "flanks.json")["rows"]:
            # Only a search target. Every previously good interval is protected
            # in the nonlinear audit of all twelve spectra.
            tangents[item["name"]] = (-0.002 if item["worst"] > -0.02 else 0.0) * factor
        for item in read(d / "shape_rows.json"):
            # Signed residual targets are independent of J. The guarded primary
            # rows can be feasible while a different seed still needs restoration.
            value = max(max(group) for group in item["residuals"])
            if value > 0:
                limit = -min(0.003, value + 0.001) * factor
            else:
                limit = -0.25 * value
            tangents[item["name"]] = limit
        for key in extra:
            tangents[key] = -0.002 * factor
        return tangents

    def accept(self, branch, idx, path, elapsed):
        purchase = time.perf_counter()
        proposal = read(path / "proposal.json")
        trust = read(path / "trust.json")
        v = read(path / "validation.json")
        assert proposal["passed"] and trust["within_limits"] and v["status"] == "cross_validated"
        assert v["parent"] == rel(self.parent) == proposal["parent"]
        assert len(v["checks"]) == 4 and all(c["passed"] for c in v["checks"].values())
        z = np.load(path / "candidate.npz")
        assert np.array_equal(self.n.cpu(), z["N_before"]) and np.array_equal(
            self.gn.cpu(), z["gradient_N0"]
        )
        with torch.no_grad():
            self.model.logits.copy_(torch.from_numpy(z["logits"]).cuda())
        self.z = self.model.logits.detach().clone()
        self.n = self.model().detach()
        self.jac = torch.autograd.grad(self.model().sum(), self.model.logits)[0]
        state = pt(saved(path, *CONFIGS[0]) / "state.pt")
        assert torch.equal(self.n.cpu(), state["N0"])
        if not (path / "gradients/joint.npz").exists():
            self.gradients(path, "core")
        joint = np.load(path / "gradients/joint.npz")
        primary = v["checks"]["100000_7"]
        result = primary["methods"]["Filon"]
        assert float(joint["value"]) == result["loss"][1]
        torch.testing.assert_close(
            torch.from_numpy(joint["N0"]) * self.jac.cpu(),
            torch.from_numpy(joint["logits"]),
            rtol=2e-14,
            atol=0,
        )
        radius = ad.controller(proposal["radius"], primary["rho"], trust["actual_occupancy"])
        checkpoint = dict(
            **state,
            logits=self.z.cpu(),
            k=self.k.cpu(),
            C2=self.bk.C2,
            maxy=self.maxy,
            gradient_N0=torch.from_numpy(joint["N0"]),
            gradient_logits=torch.from_numpy(joint["logits"]),
            qp=pt(path / "qp.pt"),
            trust=trust,
            next_radius=radius,
        )
        torch.save(checkpoint, path / "pending.pt")
        (path / "pending.pt").replace(path / "accepted.pt")
        entry = dict(
            branch=branch,
            index=idx,
            status="accepted",
            source=rel(path),
            parent=rel(self.parent),
            predicted=proposal["predicted"],
            actual=primary["actual"],
            rho=primary["rho"],
            loss=result["loss"],
            counts=result["counts"],
            radius=proposal["radius"],
            next_radius=radius,
            metric=trust["metric"],
            occupancy=trust["actual_occupancy"],
            seconds=elapsed + time.perf_counter() - purchase,
            physical_pass=all(
                a["all_positive"] and a["all_strict"]
                for t in v["checks"].values()
                for a in t["methods"].values()
            ),
        )
        atomic_json(path / "acceptance.json", entry)
        atomic_json(self.result_root / "branches" / branch / "accepted" / f"step_{idx:02d}.json", entry)
        self.log_event("accepted", **entry)
        return entry

    def advance(self, branch, idx, parent, nominal):
        root = P / "branches" / branch
        (root / "accepted").mkdir(parents=True, exist_ok=True)
        (root / "rejected").mkdir(exist_ok=True)
        dest = root / f"step_{idx:02d}"
        record = root / "accepted" / (dest.name + ".json")
        if record.exists():
            entry = read(record)
            assert entry["parent"] == rel(parent)
            return entry
        start = time.perf_counter()
        metric = BRANCHES[branch]
        limits = caps(branch)
        radius = min(nominal, limits.get("delta_N_L2", nominal)) if metric == "B" else nominal
        self.set_parent(parent)
        self.local_vjps(parent)
        first = getattr(self, "first_attempt", 0)
        for j in range(first, first + 14):
            path = dest / f"try_{j:02d}"
            failure = root / "rejected" / (dest.name + "_" + path.name + ".json")
            if (path / "interrupted.json").exists():
                radius = read(path / "interrupted.json")["retry_radius"]
                continue
            if failure.exists():
                assert read(failure)["parent"] == rel(parent)
                radius = read(failure)["retry_radius"]
                continue
            targets = self.targets(metric, radius)
            log("attempt", branch=branch, path=rel(path), radius=radius, targets=targets)
            proposal = self.project(path, radius, 1.0, metric=metric, reference=targets)
            retry = radius / 2
            reason = "initial audit or QP"
            if "predicted" in proposal:
                trust = step_metrics(path, metric, radius, limits)
                if proposal["passed"] and not trust["within_limits"]:
                    reason = "step control"
                    retry = radius * 0.98 / max(trust["ratios"].values())
                elif proposal["passed"]:
                    v = self.check(path)
                    if v["status"] == "cross_validated":
                        return self.accept(branch, idx, path, time.perf_counter() - start)
                    reason = "dynamic or independent audit"
                    self.graph = None
            if proposal.get("extrema", {}).get("violations", 0):
                reason = "off-grid gamma prime"
                exchanges = sum((x / "exchange.json").exists() for x in dest.glob("try_*"))
                if exchanges % 3 != 0:
                    retry = radius
            failed = dict(
                status="rejected",
                parent=rel(parent),
                path=rel(path),
                reason=reason,
                radius=radius,
                retry_radius=retry,
            )
            atomic_json(failure, failed)
            log("rejected", **failed)
            radius = retry
        raise RuntimeError(f"No acceptable step in fourteen attempts at {rel(dest)}")


def advance_chain(run, branch, stop, first=24, parent=START, initial=None):
    radius = initial if initial is not None else NOMINAL[BRANCHES[branch]]
    for idx in range(first, stop + 1):
        entry = run.advance(branch, idx, parent, radius)
        radius = entry["next_radius"]
        parent = ROOT / entry["source"]
        if idx < stop:
            run.set_parent(parent)
            run.local_vjps(parent)
        run.graph = None
    return parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("branch", choices=tuple(BRANCHES))
    p.add_argument("--through", type=int, default=26)
    args = p.parse_args()
    start = time.perf_counter()
    log("chain_start", branch=args.branch, through=args.through)
    try:
        assert read(BASE / "confirmation.json")["source"] == rel(START)
        if not (BASE / "gradients/shape_rows.json").exists():
            raise RuntimeError("Complete physical_amplitude.py first")
        run = Branch()
        end = advance_chain(run, args.branch, args.through)
        log("chain_complete", branch=args.branch, end=rel(end), seconds=time.perf_counter() - start)
    except BaseException:
        log(
            "interruption",
            branch=args.branch,
            seconds=time.perf_counter() - start,
            error=traceback.format_exc(),
        )
        raise


if __name__ == "__main__":
    main()
