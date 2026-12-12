"""Isolated metric controls from step 13, never eligible for the formal chain."""

import argparse
import time
import traceback

import numpy as np
from multi_rapidity_search import BASE, CONFIGS, ROOT, M, Search, atomic_json, event, read, rel
from restoration_attribution import radial


def compare(run, local=False):
    fixed = read(M / "accepted_updates/step_14.json")
    anchor = ROOT / fixed["source"]
    ref = read(anchor / "design.json")
    assert ref["parent"] == rel(BASE) and ref["metric"] == "A"
    baseline = read(anchor / "proposal.json")
    limit = baseline["delta_N_L2"]
    output = M / "metric"
    records = dict(
        anchor=rel(anchor),
        common_absolute_L2_cap=limit,
        tangent_limits=ref["targets"],
        regularization="weights sqrt(J^2+lambda^2), sqrt((J/N)^2+lambda^2); logits use identity",
        groups={"A": dict(selected=rel(anchor), attempts=[rel(anchor)])},
    )
    for name, damping, r0 in (("B", 0.001, limit), ("C", 0.01, baseline["relative_L2"])):
        choices = []
        radius = r0
        trials = []
        for j in range(5):
            folder = output / name / f"qp_{j:02d}"
            p = run.project(
                folder,
                radius,
                ref["effort"],
                metric=name,
                damping=damping,
                reference=ref["targets"],
            )
            trials.append(rel(folder))
            if not p.get("delta_N_L2"):
                if choices:
                    break
                radius *= 1.5
                continue
            ratio = p["delta_N_L2"] / limit
            if p["passed"] and ratio <= 1:
                choices.append((ratio, folder))
            if p["passed"] and 0.95 <= ratio <= 1:
                break
            if not p["passed"] and ratio < 1.0:
                radius *= 0.6
            else:
                radius *= max(0.25, min(2.0, 0.985 / ratio))
        data = records["groups"][name] = dict(attempts=trials, damping=damping, selected=None)
        if choices:
            _, path = max(choices)
            data["selected"] = rel(path)
        atomic_json(output / "design.json", records)
    for name, spec in records["groups"].items():
        if not spec["selected"]:
            continue
        path = ROOT / spec["selected"]
        z = np.load(path / "candidate.npz")
        summary = read(path / "proposal.json")
        assert summary["passed"] and summary["delta_N_L2"] <= limit
        assert z["mask"].sum() == 566 and np.array_equal(z["N_before"], run.n.cpu())
        if name != "A" and not local:
            run.check(path, CONFIGS[:1])
            run.graph = None
        spec.update(
            radius=summary["radius"],
            predicted=summary["predicted"],
            L2=summary["delta_N_L2"],
            relative_L2=summary["relative_L2"],
            Linf=summary["delta_N_Linf"],
            logit_L2=float(np.linalg.norm(z["projected"])),
            active=summary["kkt"]["families"],
            occupancy=summary["kkt"]["ratio"],
        )
        if name != "A":
            scales = z["scale"][z["mask"]]
            spec["coordinate_condition"] = float(scales.max() / scales.min())
        else:
            spec["coordinate_condition"] = 1.0
        if (path / "validation.json").exists():
            v = read(path / "validation.json")
            c = v["checks"].get("100000_7")
            if c:
                timed = read(path / "mc100000_seed7/audit.json")["timing"]
                work = (
                    sum(timed[k] for k in ("forward_s", "formal_audit_s"))
                    + summary["qp_s"]
                    + summary["audit_s"]
                    + summary["formal_initial"]["seconds"]
                )
                spec.update(
                    actual=c["actual"],
                    rho=c["rho"],
                    passed_primary=c["passed"],
                    status=v["status"],
                    work_s=work,
                    per_second=c["actual"] / work,
                    per_amplitude=c["actual"] / summary["delta_N_L2"],
                    early=c["methods"]["Filon"]["early"],
                )
        radial(path, "metric_" + name, run.original.cpu().numpy(), out=M / "radial_attribution")
        atomic_json(output / "design.json", records)
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--local", action="store_true")
    p.add_argument(
        "--validate-best",
        action="store_true",
        help="Complete all four configurations for the strongest primary control",
    )
    args = p.parse_args()
    t = time.perf_counter()
    try:
        run = Search()
        run.set_parent(BASE)
        if args.validate_best:
            f = M / "metric/design.json"
            study = read(f)
            candidates = {
                name: v
                for name, v in study["groups"].items()
                if name != "A" and v.get("passed_primary")
            }
            if candidates:
                name = max(candidates, key=lambda m: candidates[m]["actual"])
                group = candidates[name]
                study["additional_cross_validation"] = name
                validation = run.check(ROOT / group["selected"])
                group["status"] = validation["status"]
                atomic_json(f, study)
                event("metric_cross", group=name, status=validation["status"])
        else:
            compare(run, args.local)
        event("metric_complete", seconds=time.perf_counter() - t)
    except BaseException:
        event("interrupted", source="metric", error=traceback.format_exc())
        raise
