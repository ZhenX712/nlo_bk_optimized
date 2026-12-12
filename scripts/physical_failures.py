"""Diagnose failed QPs from their saved working sets. Never used to change acceptance."""

import time

import numpy as np
import torch
from multi_rapidity import ad
from multi_rapidity_search import coordinate_scale
from physical_amplitude import ROOT, P, Trial, atomic_json, base, log, read, rel
from verify_constrained_candidates import gamma_extrema_audit


def diagnose(run, path):
    t = time.perf_counter()
    design = read(path / "design.json")
    run.set_parent(ROOT / design["parent"])
    progress = read(path / "qp.progress.json")
    steps = progress["rounds"]
    model = run.model
    extra = np.load(path / "extra_log_r.npy")
    geometry = base.InitialConstraints(run.r, run.original, run.obj, extra_log_r=extra)
    groups = geometry.families(run.n, qp=True)
    sizes = {k: v.numel() for k, v in groups.items()}
    sizes.update({"evolved_" + k: 1 for k in design["targets"]})
    scale = coordinate_scale(run.jac, run.n, model.active, design["metric"], design["damping"])
    out = P / "diagnostics" / "qp_failures" / path.parents[1].name / path.parent.name / path.name
    out.mkdir(parents=True, exist_ok=True)
    with np.load(path / "qp.working_qp.npz") as data:
        q = dict(data)
    calls = []
    try:
        p, meta = base.project_qp(
            q["direction"], q["A"], q["b"], float(q["radius"]), diagnostics=calls
        )
    except RuntimeError as exc:
        return dict(path=rel(path), replay_failure=str(exc), seconds=time.perf_counter() - t)
    active = next(a[-1] for a in reversed(calls) if np.array_equal(a[1] * q["radius"], p))
    A = q["A"]
    norms = np.linalg.norm(A, axis=1)
    matrix = np.vstack([A[norms > 0] / norms[norms > 0, None], -np.eye(566), np.eye(566)])[
        active - 1
    ]
    s = np.linalg.svd(matrix, compute_uv=False)
    rank = int((s > max(matrix.shape) * np.finfo(float).eps * s[0]).sum()) if len(s) else 0
    kkt = ad.kkt(
        q,
        {"constraint_family_sizes": sizes},
        run.rn,
        run.kn,
        out,
        p,
        gamma_log_r=geometry.gamma_x.cpu().numpy(),
    )
    z = run.z.clone()
    z[model.active] += scale[model.active] * torch.from_numpy(p).cuda()
    with torch.no_grad():
        n = torch.func.functional_call(model, {"logits": z})
    safe, audit, fail = geometry.guards(n, geometry.audit(run.n), baseline_n=run.n)
    extrema = gamma_extrema_audit(run.r, n)
    errors = progress["linearized_group_error"]
    largest = max(errors, key=errors.get)
    np.savez_compressed(
        out / "replay.npz", step=p, N0=n.cpu(), logits=z.cpu(), active_singular_values=s
    )
    state = dict(
        path=rel(path),
        diagnostic_only=True,
        output=rel(out),
        max_linear_group=largest,
        last_separation=errors[largest],
        rank=rank,
        active=len(s),
        condition=float(s[0] / s[-1]) if rank else None,
        replay_matches_last_qp=bool(steps and steps[-1]["QP"] == meta),
        replay_QP=meta,
        kkt=kkt,
        nonlinear_guards=safe,
        failed_guards=fail,
        extrema=extrema,
        seconds=time.perf_counter() - t,
    )
    atomic_json(out / "audit.json", state)
    return state


if __name__ == "__main__":
    run = Trial()
    dest = P / "diagnostics" / "qp_failures"
    dest.mkdir(parents=True, exist_ok=True)
    results = []
    for f in sorted((P / "branches").glob("*/step_*/try_*/proposal.json")):
        p = f.parent
        if read(f).get("reason") != "QP" or not (p / "qp.working_qp.npz").exists():
            continue
        cached = dest / p.parents[1].name / p.parent.name / p.name / "audit.json"
        row = read(cached) if cached.exists() else diagnose(run, p)
        if "output" in row:
            out = ROOT / row["output"]
            if "strict_sites" not in row:
                n = torch.from_numpy(np.load(out / "replay.npz")["N0"]).cuda()
                signed = run.c.families(n)["Y0_strict_decrease"]
                row["strict_sites"] = [
                    dict(
                        j=j,
                        k=float(run.kn[j]),
                        k_end=float(run.kn[j + 1]),
                        residual=float(signed[j]),
                    )
                    for j in torch.where(signed > 0)[0].tolist()
                ]
                atomic_json(cached, row)
        results.append(row)
        log(
            "qp_failure_review",
            path=rel(p),
            rank=row.get("rank"),
            active=row.get("active"),
            failures=[i["family"] for i in row.get("failed_guards", [])],
            seconds=row["seconds"],
        )
    atomic_json(dest / "index.json", results)
