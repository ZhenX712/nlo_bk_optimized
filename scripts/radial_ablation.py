"""Independent reduced-variable experiments, always from historical update 3."""

import argparse
import time

import numpy as np
import torch
from adaptive_restoration import CONFIGS, ROOT, R, Run, atomic_json, base, log, read, rel

OUT = R / "radial_ablation"


def masks(r, active):
    inside = (r >= 1.199) & (r <= 3.702)
    return dict(
        A=active, B=active & inside, C=active & (r < 1), D=active & ~inside, E=active & (r >= 10)
    )


class Restricted(torch.nn.Module):
    """Only the work coordinates are free. The full anchored logits map stays intact."""

    def __init__(self, model, mask):
        super().__init__()
        self.model = model
        self.register_buffer("active", mask)
        self.register_buffer("frozen", model.logits.detach().clone())
        self.logits = torch.nn.Parameter(self.frozen.clone())

    def forward(self):
        full = torch.where(self.active, self.logits, self.frozen)
        return torch.func.functional_call(self.model, {"logits": full})


def solve(run, model, path, radius):
    first = run.proposal(path, radius, model)
    if first.get("reason") != "QP":
        return path, first
    # A strictly positive artificial inward target on a frozen row may be
    # unreachable. Restore at most half of *available* slack as safety buffer.
    # Never change the original inequalities, even in the reduced solve.
    old = run.c.gamma_point_roundoff_inward
    slack = -run.c.families(run.n)["gamma_nonincreasing"]
    assert bool((slack >= 0).all())
    try:
        run.c.gamma_point_roundoff_inward = torch.minimum(old, 0.5 * slack)
        retry = path / "feasible_buffer"
        retry.mkdir(exist_ok=True)
        np.savez_compressed(
            retry / "interior.npz",
            original=old.cpu().numpy(),
            used=run.c.gamma_point_roundoff_inward.cpu().numpy(),
            slack=slack.cpu().numpy(),
        )
        trial = run.proposal(retry, radius, model)
        return retry, trial
    finally:
        run.c.gamma_point_roundoff_inward = old


def family_removal(path):
    """Counterfactuals only on the final working rows, never used for acceptance."""
    q = np.load(path / "qp.working_qp.npz")
    info = read(path / "qp.json")
    sizes = info["constraint_family_sizes"]
    labels = np.asarray(list(sizes))[
        np.searchsorted(np.cumsum(list(sizes.values())), q["indices"], side="right")
    ]
    z = np.load(path / "candidate.npz")
    g = z["gradient_logits"][z["mask"]]
    if "scale" in z:
        g = g * z["scale"][z["mask"]]
    records = {}
    for name in ["none", *sizes, "all"]:
        rows = (labels != name) if name != "all" else np.zeros(len(labels), bool)
        try:
            p, meta = base.project_qp(
                q["direction"], q["A"][rows], q["b"][rows], float(q["radius"])
            )
            omitted = q["A"][~rows] @ p - q["b"][~rows]
            records[name] = dict(
                predicted=float(-p @ g),
                length=meta["trust_norm"],
                omitted_violations=int((omitted > 0).sum()),
            )
        except RuntimeError as e:
            records[name] = dict(error=str(e))
    atomic_json(path / "counterfactual.json", dict(diagnostic_only=True, removed=records))
    return records


def contrast(run):
    # All groups see the same primary gradient, radius and physical conditions.
    anchor = R / "trust_region_scan/x8"
    a = read(anchor / "proposal.json")
    assert a["passed"] and a["parent"] == rel(run.parent)
    target = a["delta_N_L2"]
    family_removal(anchor)
    groups = masks(run.r, run.model.active)
    result = dict(anchor=rel(anchor), target=target, common_logit_radius=a["radius"], groups={})
    for name, mask in groups.items():
        model = Restricted(run.model, mask)
        assert torch.equal(model().detach(), run.n)
        group = dict(
            dimension=int(mask.sum()),
            amplitude_gradient_norm=float(run.gn[mask].norm()),
            logit_gradient_norm=float(run.gz[mask].norm()),
            jacobian_max=float(run.jac[mask].max()),
            attempts=[],
        )
        result["groups"][name] = group
        radius = a["radius"]
        for j in range(7):
            if name == "A":
                path, trial = anchor, a
            else:
                path, trial = solve(run, model, OUT / name / f"qp_{j:02d}", radius)
            group["attempts"].append(rel(path))
            if j == 0:
                group["equal_logits"] = rel(path)
            atomic_json(OUT / "design.json", result)
            if (
                trial.get("reason") == "QP"
                or trial.get("predicted_N", 0) <= 0
                or trial.get("delta_N_L2", 0) == 0
            ):
                break
            ratio = trial["delta_N_L2"] / target
            if trial["passed"] and ratio <= 1.000000000001:
                group["bounded_amplitude"] = rel(path)
                if ratio >= 0.97:
                    break
            # Match the common amplitude bound by *new* QPs, never rescale a solution.
            if not trial["passed"]:
                if j and "bounded_amplitude" in group:
                    break
                radius *= 0.5
            else:
                new_radius = min(0.05, radius * 0.99 / ratio)
                if abs(new_radius - radius) < 1e-12:
                    break
                radius = new_radius
        atomic_json(OUT / "design.json", result)
    return result


def refine_extrema(run, design):
    """Add separation probes at failed extrema in reduced diagnostic QPs only."""
    for name, group in design["groups"].items():
        if name == "A":
            continue
        model = Restricted(run.model, masks(run.r, run.model.active)[name])
        for purpose, source in [
            ("equal_logits", group["equal_logits"]),
            ("bounded_amplitude", group["attempts"][-1]),
        ]:
            orig = read(ROOT / source / "proposal.json")
            if orig["passed"] or orig.get("extrema", {}).get("passed", True):
                continue
            centre = np.log(orig["extrema"]["r_at_max"])
            x = centre + np.linspace(-0.002, 0.002, 101)
            x = x[(x >= np.log(1e-5)) & (x <= np.log(1e3))]
            standard = run.c
            try:
                run.c = base.InitialConstraints(run.r, run.original, run.obj, extra_log_r=x)
                new = OUT / name / ("refined_" + purpose)
                new.mkdir(exist_ok=True)
                np.save(new / "extra_log_r.npy", x)
                path, proposal = solve(run, model, new, orig["radius"])
            finally:
                run.c = standard
            if rel(path) not in group["attempts"]:
                group["attempts"].append(rel(path))
            if proposal["passed"]:
                cand = torch.from_numpy(np.load(path / "candidate.npz")["N_after"]).cuda()
                assert run.c.audit(cand)["passed"]
                if purpose == "equal_logits":
                    group["equal_logits"] = rel(path)
                if proposal["delta_N_L2"] <= design["target"]:
                    previous = group.get("bounded_amplitude")
                    if (
                        not previous
                        or proposal["delta_N_L2"]
                        > read(ROOT / previous / "proposal.json")["delta_N_L2"]
                    ):
                        group["bounded_amplitude"] = rel(path)
    atomic_json(OUT / "resolved.json", design)
    return design


def evaluate(run, design):
    rows = {}
    for name, g in design["groups"].items():
        for arm in ("equal_logits", "bounded_amplitude"):
            if arm not in g:
                continue
            path = ROOT / g[arm]
            proposal = read(path / "proposal.json")
            if not proposal["passed"] or proposal["predicted_N"] <= 0:
                continue
            if rel(path) not in rows:
                if name != "A":
                    run.validate(path, CONFIGS[:1])
                v = read(path / "validation.json")["checks"]["100000_7"]
                rows[rel(path)] = dict(
                    group=name, primary=v, efficiency=v["actual"] / proposal["delta_N_L2"]
                )
                atomic_json(OUT / "dynamic.json", rows)
    eligible = [
        (v["primary"]["actual"], p)
        for p, v in rows.items()
        if v["group"] != "A" and v["primary"]["passed"]
    ]
    if eligible:
        best = ROOT / max(eligible)[1]
        check = run.validate(best, CONFIGS)
        atomic_json(OUT / "representative.json", dict(path=rel(best), check=check))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--local", action="store_true")
    args = p.parse_args()
    start = time.perf_counter()
    run = Run()
    design = contrast(run)
    if not args.local:
        evaluate(run, refine_extrema(run, design))
    log("radial_ablation", local=args.local, seconds=time.perf_counter() - start)


def small_control(run):
    """A companion A solve at the norm attained by C, without scaling old directions."""
    design = read(OUT / "resolved.json")
    cpath = ROOT / design["groups"]["C"]["equal_logits"]
    c = read(cpath / "proposal.json")
    if not c["passed"]:
        return
    a = read(ROOT / design["anchor"] / "proposal.json")
    target = c["delta_N_L2"]
    radius = target * a["radius"] / a["delta_N_L2"]
    result = dict(C=rel(cpath), target=target, attempts=[])
    for i in range(4):
        path, proposal = solve(run, run.model, OUT / "A_small" / f"qp_{i:02d}", radius)
        result["attempts"].append(rel(path))
        atomic_json(OUT / "small_control.json", result)
        if not proposal.get("delta_N_L2"):
            break
        ratio = proposal["delta_N_L2"] / target
        if proposal["passed"] and abs(ratio - 1) < 0.015:
            result["A"] = rel(path)
            result["ratio"] = ratio
            result["A_check"] = run.validate(path, CONFIGS[:1])["checks"]["100000_7"]
            result["C_check"] = read(cpath / "validation.json")["checks"]["100000_7"]
            atomic_json(OUT / "small_control.json", result)
            return
        radius /= ratio
