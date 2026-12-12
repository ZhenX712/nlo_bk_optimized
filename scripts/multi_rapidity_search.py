"""Pareto search in the native full grid. Reuses the adaptive projection and audits."""

import argparse
import time
import traceback
from functools import partial

import numpy as np
import torch
from multi_rapidity import (
    BASE,
    CONFIGS,
    OLD,
    ROOT,
    STEP,
    Experiment,
    M,
    ad,
    atomic_json,
    base,
    event,
    pt,
    read,
    rel,
    saved,
)


class Coordinates(torch.nn.Module):
    """Whitened local coordinate h, exact nonlinear anchored logits u=u_old+scale*h."""

    def __init__(self, model, scale):
        super().__init__()
        self.original = model
        self.register_buffer("scale", scale)
        self.register_buffer("active", model.active)
        self.register_buffer("origin", model.logits.detach().clone())
        self.logits = torch.nn.Parameter(torch.zeros_like(model.logits))

    def forward(self):
        return torch.func.functional_call(
            self.original, {"logits": self.origin + self.scale * self.logits}
        )


def coordinate_scale(jac, n, active, metric, damping=1e-3):
    # Add a dimensionless quadratic penalty on large logit excursions in nearly
    # singular amplitude coordinates. No amplitude or physics clipping.
    scale = torch.ones_like(jac)
    if metric == "A":
        return scale
    if metric not in ("B", "C"):
        raise ValueError(metric)
    weight = jac[active] if metric == "B" else jac[active] / n[active]
    if not damping > 0:
        raise ValueError("A positive metric regularizer is required")
    scale[active] = torch.rsqrt(weight.square() + damping**2)
    return scale


def get(path, key):
    return np.load(path / "gradients" / (key + ".npz"))


def policy(before, after):
    """One method and seed. Evolved infeasibility is never labeled as physics success."""
    reasons = []
    changes = []
    if not (after["joint"] < before["joint"] and base.primary_improves(before, after)):
        reasons.append("positivity objective / maximum / minimum / integral / count")
    for a, b in zip(before["by_y"], after["by_y"], strict=True):
        assert a["y"] == b["y"]
        y = a["y"]
        if not a["below_floor"]:
            if b["below_floor"]:
                reasons.append(f"lost positivity at {y}")
        elif b["below_floor"] and (
            b["positivity"] >= a["positivity"]
            or b["maximum"] >= a["maximum"]
            or b["minimum"] <= a["minimum"]
            or b["negative_points"] > a["negative_points"]
            or b["integral_logk"] > a["integral_logk"]
        ):
            reasons.append(f"failed slice restoration at {y}")
        if y <= 0.8:
            if a["strict_decrease_violations"] == 0 and b["strict_decrease_violations"]:
                reasons.append(f"lost strict shape at {y}")
            if (
                y == 0.2
                and a["shape"] > 0
                and b["shape"] > 0
                and (
                    b["shape"] >= a["shape"]
                    or b["slope_max"] >= a["slope_max"]
                    or b["rising_intervals"] > a["rising_intervals"]
                    or b["strict_decrease_violations"] > a["strict_decrease_violations"]
                )
            ):
                reasons.append("Y=0.2 restoration")
        changes.append(
            dict(
                y=y,
                **{
                    key: b[key] - a[key]
                    for key in (
                        "negative_points",
                        "below_floor",
                        "minimum",
                        "maximum",
                        "positivity",
                        "integral_logk",
                        "width",
                        "shape",
                        "slope_max",
                        "strict_decrease_violations",
                        "rising_intervals",
                        "flat",
                    )
                },
            )
        )
    return reasons, changes


def extra_rows(run, path, scale, radius, effort):
    mask = run.model.active
    tangents = {}
    low = path / "gradients/early.npz"
    active = low.exists()
    key = "early" if active else "early_guard"
    block = get(path, key)
    row = torch.from_numpy(block["logits"]).cuda()[mask] * scale[mask]
    value = float(block["value"])
    relative = radius / STEP["next_radius"]
    if active:
        # Independent feasibility-restoration target. Positive residual remains explicit.
        target = -min(effort * relative, 1.5) * value
    else:
        target = -0.5 * value
    tangents[key] = (row, target)
    edges = path / "gradients/edges.json"
    if edges.exists():
        e = read(edges)
        for item in e["edges"]:
            key = item["name"]
            data = get(path, key)
            g = torch.from_numpy(data["logits"]).cuda()[mask] * scale[mask]
            # Push both flanks inward while the violation is present. Otherwise
            # retain half the slack at the limiting already-protected interval.
            bound = -0.006 * relative if e["starts"] else -0.5 * item["residual"]
            if item["index"] in e.get("centers", []):
                # Peak from the worst seed in the small low-Y guard set;
                # the tangent itself always uses the primary run.
                bound = -min(0.022 * relative, max(t[1] for t in e["peaks"]) + 0.003)
            tangents[key] = (g, bound)
    # Baseline guard diagnostics ran independently of the first QP.
    if path == BASE:
        return tangents
    for file in sorted((path / "gradients").glob("guard_*.npz")):
        data = np.load(file)
        current = float(data["value"])
        if current > 0:
            continue
        if file.stem.startswith("guard_positive") and current < -0.02:
            continue
        if file.stem.startswith("guard_shape") and current < -0.1:
            continue
        if file.stem.endswith("_diagnostic"):
            continue
        g = torch.from_numpy(data["logits"]).cuda()[mask] * scale[mask]
        tangents[file.stem] = (g, -0.5 * current)
    return tangents


def changed_support(d1, d2, method, obj):
    def arrays(d):
        if method == "Filon":
            s = np.load(d / "state.npz")["spectrum"]
        else:
            s = np.load(d / "formal_spectra.npz")[method]
        t = torch.from_numpy(s).to(obj.k.device)
        return base.negative_residuals(t, obj) > 0, base.strict_slope_residuals(t[:5], obj) > 0

    a, b = arrays(d1)
    c, d = arrays(d2)
    return dict(
        new_floor_failures=(c & ~a).nonzero().tolist(),
        new_early_failures=(d & ~b).nonzero().tolist(),
    )


class Search(Experiment):
    result_root = M
    extra_source = OLD

    def probes(self, path):
        return np.load(self.extra_source / "extra_log_r.npy")

    def gradient_path(self, path):
        return path

    def set_parent(self, path):
        self.parent = path
        z = np.load(path / "candidate.npz")
        self.z = torch.from_numpy(z["logits"]).cuda()
        with torch.no_grad():
            self.model.logits.copy_(self.z)
        self.n = self.model().detach()
        assert np.array_equal(self.n.cpu(), z["N_after"])
        self.jac = torch.autograd.grad(self.model().sum(), self.model.logits)[0]
        self.audit = self.c.audit(self.n)
        assert self.audit["passed"]
        joint = get(path, "joint")
        self.gn = torch.from_numpy(joint["N0"]).cuda()
        self.gz = torch.from_numpy(joint["logits"]).cuda()
        torch.testing.assert_close(self.jac * self.gn, self.gz, rtol=2e-14, atol=0)
        assert float(joint["value"]) == self.inspect(path, *CONFIGS[0])["Filon"]["joint"]
        self.priors = {}

    def project(self, path, radius, effort, metric="A", damping=1e-3, reference=None):
        scale = coordinate_scale(self.jac, self.n, self.model.active, metric, damping)
        model = self.model if metric == "A" else Coordinates(self.model, scale)
        if reference is None:
            tangents = extra_rows(self, self.parent, scale, radius, effort)
        else:
            tangents = {}
            mask = self.model.active
            for name, limit in reference.items():
                g = torch.from_numpy(get(self.gradient_path(self.parent), name)["logits"]).cuda()
                tangents[name] = (g[mask] * scale[mask], limit)
        path.mkdir(parents=True, exist_ok=True)
        spec = dict(
            parent=rel(self.parent),
            radius=radius,
            metric=metric,
            damping=damping,
            effort=effort,
            targets={k: v[1] for k, v in tangents.items()},
        )
        f = path / "design.json"
        if f.exists():
            assert read(f) == spec
        else:
            atomic_json(f, spec)
        p = self.proposal(
            path,
            radius,
            model,
            extra_log_r=self.probes(path),
            tangents=tangents,
            scale=None if metric == "A" else scale,
            event=self.log_event,
            gauss=partial(ad.initial_gauss, root=self.result_root),
        )
        if "predicted" in p:
            z = np.load(path / "candidate.npz")
            d = z["projected"]
            delta = z["N_after"] - z["N_before"]
            assert np.array_equal(self.n.cpu(), z["N_before"])
            predicted = {}
            for g in sorted((self.gradient_path(self.parent) / "gradients").glob("*.npz")):
                if ".tmp" in g.name:
                    continue
                data = np.load(g)
                predicted[g.stem] = dict(
                    logits=float(-data["logits"][z["mask"]] @ d),
                    amplitude=float(-data["N0"] @ delta),
                    before=float(data["value"]),
                )
            atomic_json(path / "predictions.json", predicted)
            if "early" in predicted and predicted["early"]["logits"] <= 0:
                return dict(p, passed=False, reason="nonpositive early prediction")
        return p

    def compare(self, path, mc, seed):
        b = self.inspect(self.parent, mc, seed)
        a = self.inspect(path, mc, seed)
        rows = {}
        for method in ("Filon", "Gauss24", "Gauss40"):
            old, new = b[method], a[method]
            reasons, changes = policy(old, new)
            d1, d2 = saved(self.parent, mc, seed), saved(path, mc, seed)
            variation = changed_support(d1, d2, method, self.obj)
            if variation["new_floor_failures"]:
                reasons.append("new floor failures")
            if variation["new_early_failures"]:
                reasons.append("new low-Y shape violations")

            rows[method] = dict(
                passed=not reasons,
                reasons=reasons,
                changes=changes,
                support=variation,
                loss=[old["joint"], new["joint"]],
                early=[old["low_shape"], new["low_shape"]],
                worst=[old["worst"], new["worst"]],
                counts=[old["negative_points"], new["negative_points"]],
                all_positive=new["all_positive"],
                all_strict=new["all_strict"],
            )
        old, new = b["Filon"], a["Filon"]
        actual = old["joint"] - new["joint"]
        primary = (mc, seed) == CONFIGS[0]
        rho = actual / read(path / "proposal.json")["predicted"] if primary else None
        valid = all(x["passed"] for x in rows.values()) and (not primary or rho >= 0.5)
        return dict(
            before=rel(saved(self.parent, mc, seed)),
            after=rel(saved(path, mc, seed)),
            passed=valid,
            actual=actual,
            rho=rho,
            methods=rows,
        )

    def check(self, path, configs=CONFIGS):
        output = path / "validation.json"
        v = (
            read(output)
            if output.exists()
            else dict(parent=rel(self.parent), checks={}, status="provisional")
        )
        assert v["parent"] == rel(self.parent)
        for mc, seed in configs:
            key = f"{mc}_{seed}"
            if key not in v["checks"] or "support" not in v["checks"][key]["methods"]["Filon"]:
                atomic_json(output, v)
                v["checks"][key] = self.compare(path, mc, seed)
                c = v["checks"][key]
                self.log_event(
                    "check",
                    path=rel(path),
                    config=key,
                    passed=c["passed"],
                    actual=c["actual"],
                    reasons=c["methods"]["Filon"]["reasons"],
                )
                atomic_json(output, v)
            if not v["checks"][key]["passed"]:
                v["status"] = "rejected"
                break
        if len(v["checks"]) == len(CONFIGS) and all(c["passed"] for c in v["checks"].values()):
            v["status"] = "cross_validated"
        atomic_json(output, v)
        return v


def reject(path, why):
    d = M / "rejected_updates" / (path.parent.name + "_" + path.name + ".json")
    if not d.exists():
        atomic_json(d, dict(path=rel(path), reason=why))
        event("rejected", path=rel(path), reason=why)


def commit(run, path, index):
    from multi_early import edge_vjps

    v = read(path / "validation.json")
    p = read(path / "proposal.json")
    assert v["status"] == "cross_validated" and p["passed"] and p["dimension"] == 566
    assert set(v["checks"]) == {f"{m}_{s}" for m, s in CONFIGS}
    assert "metric" not in path.parts and read(path / "design.json")["metric"] == "A"
    for m, s in CONFIGS:
        item = v["checks"][f"{m}_{s}"]
        assert item["passed"] and item["before"] == rel(saved(run.parent, m, s))
        assert item["after"] == rel(saved(path, m, s))
    primary = v["checks"]["100000_7"]
    z = np.load(path / "candidate.npz")
    assert np.array_equal(run.n.cpu(), z["N_before"])
    assert np.array_equal(run.gn.cpu(), z["gradient_N0"])
    run.z = torch.from_numpy(z["logits"]).cuda()
    with torch.no_grad():
        run.model.logits.copy_(run.z)
    run.n = run.model().detach()
    run.jac = torch.autograd.grad(run.model().sum(), run.model.logits)[0]
    assert np.array_equal(run.n.cpu(), z["N_after"])
    if not (path / "gradients/joint.npz").exists():
        run.gradients(path, "core")
    state = pt(saved(path, *CONFIGS[0]) / "state.pt")
    assert torch.equal(run.n.cpu(), state["N0"])
    after = get(path, "joint")
    assert float(after["value"]) == primary["methods"]["Filon"]["loss"][1]
    gradn = torch.from_numpy(after["N0"])
    gradz = torch.from_numpy(after["logits"])
    torch.testing.assert_close(
        torch.autograd.grad(run.model(), run.model.logits, gradn.cuda())[0].cpu(),
        gradz,
        rtol=2e-14,
        atol=0,
    )
    if index < 23:
        from multi_guards import protect

        protect(run, path)
        edge_vjps(run, path)
    data = dict(
        **state,
        logits=run.z.cpu(),
        C2=run.bk.C2,
        k=run.k.cpu(),
        maxy=3.0,
        gradient_N0=gradn,
        gradient_logits=gradz,
    )
    torch.save(data, path / "pending.pt")
    (path / "pending.pt").replace(path / "accepted.pt")
    next_radius = ad.controller(p["radius"], primary["rho"], p["kkt"]["ratio"])
    r = dict(
        index=index,
        status="accepted",
        source=rel(path),
        parent=rel(run.parent),
        radius=p["radius"],
        ratio=p["kkt"]["ratio"],
        rho=primary["rho"],
        predicted=p["predicted"],
        actual=primary["actual"],
        next_radius=next_radius,
        loss=primary["methods"]["Filon"]["loss"],
        early=primary["methods"]["Filon"]["early"],
        counts=primary["methods"]["Filon"]["counts"],
        physical_pass=all(
            q["all_positive"] and q["all_strict"]
            for a in v["checks"].values()
            for q in a["methods"].values()
        ),
    )
    atomic_json(M / "accepted_updates" / f"step_{index:02d}.json", r)
    event("accepted", **r)
    run.graph = None
    run.set_parent(path)


def continuation(run, updates):
    history = sorted((M / "accepted_updates").glob("step_*.json"))
    last = read(history[-1]) if history else None
    run.set_parent(ROOT / last["source"] if last else BASE)
    radius = (last or STEP)["next_radius"]
    for idx in range(14 + len(history), 14 + updates):
        if all(
            run.inspect(run.parent, m, s)["Filon"]["joint"] == 0
            and run.inspect(run.parent, m, s)["Filon"]["low_shape"] == 0
            for m, s in CONFIGS
        ):
            return "restored"
        for attempt in range(8):
            path = M / "proposals" / f"step_{idx:02d}" / f"try_{attempt:02d}"
            if (path / "proposal.json").exists():
                p = read(path / "proposal.json")
                assert p["parent"] == rel(run.parent) and radius == p["radius"]
            else:
                if idx == 14 and attempt == 1:
                    from multi_early import edge_vjps

                    edge_vjps(run, BASE, baseline=True)
                effort = 0.30 if idx == 14 and not attempt else 0.8
                p = run.project(path, radius, effort)
            if p["passed"]:
                v = run.check(path)
                if v["status"] == "cross_validated":
                    commit(run, path, idx)
                    radius = read(M / "accepted_updates" / f"step_{idx:02d}.json")["next_radius"]
                    break
                reject(path, "failed dynamic audit")
                run.graph = None
            else:
                reject(path, p.get("reason", "initial constraints"))
            radius /= 2
        else:
            return "no_certified_direction_in_eight_attempts"
    return "requested_updates_completed"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=10)
    args = parser.parse_args()
    start = time.perf_counter()
    event("search_start", updates=args.updates)
    try:
        run = Search()
        if not (BASE / "gradients/joint.npz").exists():
            raise RuntimeError("First run multi_rapidity.py primary")
        for m, s in CONFIGS:
            run.inspect(BASE, m, s)
        status = continuation(run, args.updates)
        event("finished", status=status, seconds=time.perf_counter() - start)
    except BaseException:
        event("interrupted", error=traceback.format_exc(), seconds=time.perf_counter() - start)
        raise


if __name__ == "__main__":
    main()
