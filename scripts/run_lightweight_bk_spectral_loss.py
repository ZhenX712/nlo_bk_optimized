"""One archived physical input, three lightweight projected training updates.

No four-configuration validation, Gauss audit, HERA, multiprecision or mechanism
diagnostics are invoked in the training loop. All candidates remain experimental.
"""

import argparse
import hashlib
import json
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import constrained_initial_state_optimization as base
import numpy as np
import torch
from adaptive_restoration import controller
from multi_rapidity_search import Coordinates, coordinate_scale
from verify_constrained_candidates import gamma_extrema_audit

from nlo_torch.spectral_refiner import DifferentiableBKSpectralLoss
from nlo_torch.spectral_refiner.api import rapidity_indices
from nlo_torch.spectral_refiner.objectives import focused, residuals

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/adaptive_trust_region_restoration/proposals/step_13/try_00/accepted.pt"


def jsonable(v):
    if torch.is_tensor(v):
        return v.detach().cpu().tolist()
    if isinstance(v, dict):
        return {k: jsonable(x) for k, x in v.items()}
    if isinstance(v, (tuple, list)):
        return [jsonable(x) for x in v]
    return v


def save_json(p, d):
    p.write_text(json.dumps(jsonable(d), indent=2, allow_nan=False) + "\n")


def sync():
    torch.cuda.synchronize()


def numbers(out):
    return dict(
        total=float(out.total_loss.detach()),
        positivity=float(out.positivity_loss.detach()),
        monotonicity=float(out.monotonicity_loss.detach()),
        per_positivity=out.per_rapidity_positivity,
        per_monotonicity=out.per_rapidity_monotonicity,
        y=out.rapidities,
        **out.metrics,
    )


def save_state(path, out, n, model):
    path.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        path / "state.npz",
        r=out.flow.r.cpu().numpy(),
        N0=n.detach().cpu().numpy(),
        logits=model.logits.detach().cpu().numpy(),
        y=out.flow.y.cpu().numpy(),
        NrY=out.flow.N.detach().cpu().numpy(),
        target_y=out.rapidities.cpu().numpy(),
        spectra=out.spectra.detach().cpu().numpy(),
    )
    # Full immutable sampling/step replay retained locally; JSON metadata is portable.
    torch.save(out.flow.replay.to("cpu"), path / "replay.pt")
    save_json(path / "replay.json", out.flow.replay.metadata())
    save_json(path / "metrics.json", numbers(out))


def backward(out, n, model, path):
    model.zero_grad(set_to_none=True)
    n.retain_grad()
    marks = []

    def enter_bk(g):
        sync()
        marks.append(time.perf_counter())
        return g

    handle = out.flow.N.register_hook(enter_bk)
    sync()
    started = time.perf_counter()
    out.total_loss.backward()  # single combined backward, all five rapidities/components
    sync()
    ended = time.perf_counter()
    handle.remove()
    assert len(marks) == 1 and torch.isfinite(n.grad).all() and n.grad.norm() > 0
    g = model.logits.grad.detach().clone()
    assert torch.isfinite(g).all() and g.norm() > 0
    np.savez_compressed(
        path / "gradient.npz", dLoss_dN0=n.grad.cpu().numpy(), logits_gradient=g.cpu().numpy()
    )
    timing = dict(
        out.timing,
        backward_s=ended - started,
        bk_backward_s=ended - marks[0],
        loss_filon_backward_s=marks[0] - started,
        gradient_norm=float(n.grad.norm()),
        logits_gradient_norm=float(g.norm()),
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        accepted_rk_steps=len(out.flow.replay.steps),
        combined_backward_calls=1,
    )
    save_json(path / "performance.json", timing)
    print("BACKWARD", path.name, timing, flush=True)
    return g, n.grad.detach().clone(), timing


def policy(before, after):
    reasons = []
    if after["total"] >= before["total"]:
        reasons.append("combined focused loss did not decrease")
    # Protect every previously feasible target slice. No invisible trade of positivity
    # or shape that had already passed; infeasible slices retain their explicit metrics.
    for i in range(len(before["y"])):
        for key in ("floor_violations", "strict_violations"):
            if before[key][i] == 0 and after[key][i] > 0:
                reasons.append(f"lost {key} at Y={before['y'][i]}")
        if (
            after["positivity_max"][i] > before["positivity_max"][i]
            and before["positivity_max"][i] > 0
        ):
            reasons.append(f"negative depth worsened at Y={before['y'][i]}")
    return reasons


def final_review(args):
    """One final 500k/seed7 check, plus initial-only independent Gauss24/40.

    The archived same-input 500k trajectory is reused for the before comparison.
    This is outside the training loop and is not four-budget certification.
    """
    destination = ROOT / args.output
    summary = json.loads((destination / "summary.json").read_text())
    path = destination / summary["final"]
    dest = destination / "final_mc500000_seed7"
    dest.mkdir(exist_ok=True)
    if (dest / "review.json").exists():
        raise ValueError("Final review already exists; never overwrite results")
    r, _, k, bk, physics, obj, _ = base.setup(ROOT / "results/constrained_gradient_optimization")
    state = np.load(path / "state.npz")
    n = r.new_tensor(state["N0"])
    layer = DifferentiableBKSpectralLoss(
        r, k, replace(bk, MCINTPOINTS=500000), plan=obj.plan, profile=True
    )
    cached = ROOT / "results/adaptive_trust_region_restoration/long_rapidity_validation/step_13"
    old = np.load(cached / "trajectory.npz")
    archived = torch.load(SOURCE, weights_only=False, map_location="cpu")
    assert np.array_equal(old["NrY"][0], archived["N0"].numpy())
    assert np.array_equal(old["r"], r.cpu().numpy()) and np.array_equal(old["k"], k.cpu().numpy())
    provenance = json.loads((cached / "provenance.json").read_text())
    assert provenance["MC"] == 500000 and provenance["seed"] == 7 and provenance["C2"] == bk.C2
    old_record = json.loads((ROOT / provenance["source"] / "record.json").read_text())
    assert old_record["replay"]["config"] == {
        key: str(value) for key, value in asdict(replace(bk, MCINTPOINTS=500000)).items()
    }
    with torch.no_grad():
        ids = rapidity_indices(r.new_tensor(old["y"]), layer.targets)
        s = obj.spectra(r.new_tensor(old["NrY"]).index_select(0, ids))
        pos, mono = residuals(s, k)
        p, m = [torch.stack([focused(v) for v in x]) for x in (pos, mono)]
        before = dict(
            total=float(p.sum() + p.max() + m.sum() + m.max()),
            positivity=float(p.sum() + p.max()),
            monotonicity=float(m.sum() + m.max()),
            negative_count=(s < 0).sum(-1),
            floor_violations=(pos > 0).sum(-1),
            strict_violations=(mono > 0).sum(-1),
            rising_intervals=(s.diff() > 0).sum(-1),
            flat_intervals=(s.diff() == 0).sum(-1),
            positivity_max=pos.relu().amax(-1),
            monotonicity_max=mono.relu().amax(-1),
            minimum=s.amin(-1),
            y=layer.targets,
        )
        print("FINAL 500000/seed7 real forward to Y=10", flush=True)
        torch.cuda.reset_peak_memory_stats()
        out = layer(n)
    after = numbers(out)
    np.savez_compressed(
        dest / "state.npz",
        r=r.cpu().numpy(),
        k=k.cpu().numpy(),
        N0=state["N0"],
        y=out.flow.y.cpu().numpy(),
        NrY=out.flow.N.cpu().numpy(),
        spectra=out.spectra.cpu().numpy(),
        before_spectra=s.cpu().numpy(),
    )
    save_json(dest / "replay.json", out.flow.replay.metadata())
    torch.save(out.flow.replay.to("cpu"), dest / "replay.pt")
    safe, audit, gauss = base.formal_initial_guard(r, n, k, physics, archived["N0"].cuda())
    np.savez_compressed(dest / "initial_gauss.npz", Gauss24=gauss[0], Gauss40=gauss[1])
    reasons = policy(jsonable(before), jsonable(after))
    review = dict(
        before=before,
        after=after,
        comparison_reasons=reasons,
        dynamic_loss_improved=not reasons,
        before_source=str(cached.relative_to(ROOT)),
        initial_independent_guard=safe,
        initial_audit=audit,
        timing=out.timing,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        scope="Experimental single 500k/seed7 final check; not production certification",
    )
    save_json(dest / "review.json", review)
    save_json(destination / "summary.before_final_review.json", summary)
    summary["final_cross_check"] = "final_mc500000_seed7/review.json"
    save_json(destination / "summary.json", summary)
    print("FINAL REVIEW", jsonable(review), flush=True)


def run(args):
    destination = ROOT / args.output
    destination.mkdir(parents=True, exist_ok=True)
    if not args.resume_baseline and (
        (destination / "summary.json").exists() or (destination / "baseline/state.npz").exists()
    ):
        raise ValueError(
            "Use a fresh output directory; historical experiments are never overwritten"
        )
    r, _, k, bk, physics, obj, _ = base.setup(ROOT / "results/constrained_gradient_optimization")
    source = torch.load(SOURCE, weights_only=False, map_location="cpu")
    assert torch.equal(source["r"], r.cpu()) and torch.equal(source["k"], k.cpu())
    n0 = source["N0"].cuda()
    model = base.FullGridLogits(n0)
    assert int(model.active.sum()) == 566 and torch.equal(model(), n0)
    bk = replace(bk, MCINTPOINTS=100000)
    layer = DifferentiableBKSpectralLoss(r, k, bk, plan=obj.plan, profile=True)
    constraints = base.InitialConstraints(r, n0, obj)
    audit = constraints.audit(n0)
    ext = gamma_extrema_audit(r.cpu(), n0.cpu())
    assert audit["passed"] and ext["passed"], (audit, ext)
    binding = dict(
        source=str(SOURCE.relative_to(ROOT)),
        sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        C2=bk.C2,
        targets=layer.targets,
        MC=100000,
        seed=7,
        initial=audit,
        gamma_extrema=ext,
        metric="B",
        metric_regularization=0.001,
        requested_updates=args.updates,
        experimental=True,
        production_acceptance_gate="unchanged; not passed",
    )
    if args.resume_baseline:
        assert json.loads((destination / "input.json").read_text()) == jsonable(binding)
    else:
        save_json(destination / "input.json", binding)
        np.savez_compressed(
            destination / "input.npz",
            r=r.cpu().numpy(),
            k=k.cpu().numpy(),
            N0=n0.cpu().numpy(),
            C2=bk.C2,
            active=model.active.cpu().numpy(),
        )
    torch.cuda.reset_peak_memory_stats()
    n = model()
    path = destination / "baseline"
    radius, records, timings, probes = args.radius, [], [], []
    first_step = 1
    if args.resume_baseline:
        # Restore an exactly matching saved state AND its own gradient. No
        # gradient from a previous accepted state is carried to a new initial.
        previous = json.loads((destination / "summary.json").read_text())
        backup = destination / f"summary.before_resume_{time.time_ns()}.json"
        backup.write_text((destination / "summary.json").read_text())
        records, timings = previous["records"], previous["timings"]
        known = {(v["step"], v["trial"]) for v in records}
        for f in sorted(destination.glob("update_*/try_*/decision.json")):
            d = json.loads(f.read_text())
            if (d["step"], d["trial"]) not in known:
                records.append(d)
        accepted_records = [v for v in records if v["status"] == "accepted_experimental"]
        if accepted_records:
            last = accepted_records[-1]
            first_step = last["step"] + 1
            path = destination / f"update_{last['step']:02d}" / f"try_{last['trial']:02d}"
            radius = controller(last["radius"], last["rho"], last["occupancy"])
        timings = [
            dict(state=str(f.parent.relative_to(destination)), **json.loads(f.read_text()))
            for f in sorted(destination.rglob("performance.json"))
        ]
        z = np.load(path / "state.npz")
        with torch.no_grad():
            model.logits.copy_(r.new_tensor(z["logits"]))
        n = model()
        assert np.array_equal(z["N0"], n.detach().cpu().numpy())
        m = json.loads((path / "metrics.json").read_text())
        out = SimpleNamespace(
            total_loss=r.new_tensor(m["total"]),
            positivity_loss=r.new_tensor(m["positivity"]),
            monotonicity_loss=r.new_tensor(m["monotonicity"]),
            per_rapidity_positivity=r.new_tensor(m["per_positivity"]),
            per_rapidity_monotonicity=r.new_tensor(m["per_monotonicity"]),
            rapidities=r.new_tensor(m["y"]),
            metrics={
                key: r.new_tensor(m[key])
                for key in (
                    "negative_count",
                    "floor_violations",
                    "positivity_max",
                    "strict_violations",
                    "monotonicity_max",
                    "rising_intervals",
                    "flat_intervals",
                    "minimum",
                )
            },
            flow=SimpleNamespace(
                N=r.new_tensor(z["NrY"]),
                y=r.new_tensor(z["y"]),
                r=r,
                replay=torch.load(path / "replay.pt", weights_only=False).to(r.device),
            ),
        )
        for file in sorted(destination.glob("update_*/try_*/candidate.npz")):
            peaks = []
            gamma_extrema_audit(r.cpu(), torch.from_numpy(np.load(file)["N0"]), failed_log_r=peaks)
            if peaks:
                probes.extend(np.add.outer(peaks, np.linspace(-0.002, 0.002, 101)).ravel())
    else:
        print("BASELINE real adaptive BK to Y=10", flush=True)
        out = layer(n)
        save_state(path, out, n, model)
    print("BASELINE", jsonable(numbers(out)), flush=True)
    accepted = False
    for step in range(first_step, args.updates + 1):
        iteration_start = time.perf_counter()
        if args.resume_baseline and step == first_step:
            cached = np.load(path / "gradient.npz")
            g, gn = (r.new_tensor(cached[key]) for key in ("logits_gradient", "dLoss_dN0"))
            print("REUSE identical saved-state gradient", path, flush=True)
        else:
            g, gn, perf = backward(out, n, model, path)
            timings.append(dict(state=str(path.relative_to(destination)), **perf))
        before = jsonable(numbers(out))
        parent_n = n.detach().clone()
        parent_u = model.logits.detach().clone()
        parent_audit = constraints.audit(parent_n)
        jac = torch.autograd.grad(model().sum(), model.logits)[0].detach()
        scale = coordinate_scale(jac, parent_n, model.active, "B")
        accepted = False
        existing = list((destination / f"update_{step:02d}").glob("try_*"))
        offset = max((int(p.name[4:]) + 1 for p in existing), default=0)
        for trial in range(offset, offset + args.max_trials):
            folder = destination / f"update_{step:02d}" / f"try_{trial:02d}"
            folder.mkdir(parents=True)
            if probes:
                constraints = base.InitialConstraints(r, n0, obj, extra_log_r=probes)
            white = Coordinates(model, scale)
            try:
                p, qi = base.projected_direction(
                    white, constraints, g * scale, radius, folder / "qp"
                )
            except Exception as exc:
                save_json(
                    folder / "failure.json", dict(error=str(exc), traceback=traceback.format_exc())
                )
                records.append(
                    dict(step=step, trial=trial, status="QP_failed", radius=radius, error=str(exc))
                )
                radius /= 2
                continue
            du = torch.zeros_like(g)
            du[model.active] = scale[model.active] * p
            candidate_u = model.logits.detach() + du
            cn = torch.func.functional_call(model, {"logits": candidate_u}).detach()
            delta = cn - parent_n
            safe, ca, failures = constraints.guards(cn, parent_audit, baseline_n=parent_n)
            peaks = []
            ex = gamma_extrema_audit(r.cpu(), cn.cpu(), failed_log_r=peaks)
            if peaks:
                # Reuse the existing continuous-extremum exchange neighbourhood.
                probes.extend(np.add.outer(peaks, np.linspace(-0.002, 0.002, 101)).ravel())
            predicted = float(-(gn * delta).sum())
            row = dict(
                step=step,
                trial=trial,
                radius=radius,
                prediction=predicted,
                du_l2=float(du.norm()),
                du_linf=float(du.abs().max()),
                dN_l2=float(delta.norm()),
                dN_linf=float(delta.abs().max()),
                linear_dN_l2=float((jac * du).norm()),
                occupancy=float(delta.norm() / radius),
                relative_l2=float((delta / parent_n).norm()),
                relative_max=float((delta / parent_n).abs().max()),
                initial=ca,
                gamma_extrema=ex,
                initial_failures=failures,
                qp_seconds=qi["seconds"],
            )
            np.savez_compressed(
                folder / "candidate.npz",
                N0=cn.cpu().numpy(),
                du=du.cpu().numpy(),
                delta_N0=delta.cpu().numpy(),
                jacobian=jac.cpu().numpy(),
            )
            if not safe or not ex["passed"] or float(delta.norm()) > radius or predicted <= 0:
                row["status"] = "rejected_before_BK"
                save_json(folder / "decision.json", row)
                records.append(row)
                radius /= 2
                continue
            # One representative replay central difference. No per-target backward.
            if step == 1 and not (destination / "direction_check.json").exists():
                values = []
                with torch.no_grad():
                    for sign in (1, -1):
                        q = layer(parent_n + sign * 0.1 * delta, replay=out.flow.replay)
                        values.append(float(q.total_loss))
                        del q
                fd = (values[0] - values[1]) / 0.2
                ad = float((gn * delta).sum())
                save_json(
                    destination / "direction_check.json",
                    dict(
                        analytic=ad,
                        replay_fd=fd,
                        relative_error=abs(fd - ad) / max(abs(fd), abs(ad)),
                        epsilon=0.1,
                        note=(
                            "Frozen sampling/accepted steps; dynamic UV and active loss branches "
                            "retained. Not historical acceptance_gate."
                        ),
                    ),
                )
            # Preserve the candidate graph for the next iteration; no duplicate BK
            # solely to reconstruct a graph after acceptance.
            with torch.no_grad():
                model.logits.copy_(candidate_u)
            nn = model()
            torch.cuda.reset_peak_memory_stats()
            print("DYNAMIC FORWARD", step, trial, "Ymax=10; five target spectra", flush=True)
            co = layer(nn)
            after = jsonable(numbers(co))
            actual = before["total"] - after["total"]
            reasons = policy(before, after)
            row.update(
                actual=actual,
                rho=actual / predicted,
                before=before,
                after=after,
                reasons=reasons,
                iteration_s=time.perf_counter() - iteration_start,
            )
            save_state(folder, co, nn, model)
            if reasons:
                with torch.no_grad():
                    model.logits.copy_(parent_u)
                row["status"] = "rejected_dynamic"
                radius /= 2
                del co, nn
            else:
                row["status"] = "accepted_experimental"
                accepted = True
                out, n, path = co, nn, folder
                radius = controller(radius, row["rho"], row["occupancy"])
            save_json(folder / "decision.json", row)
            records.append(row)
            save_json(destination / "progress.json", dict(records=records, timings=timings))
            print("DECISION", step, trial, row["status"], actual, row["rho"], flush=True)
            if accepted:
                break
        if not accepted:
            break
    # Gradient at the final accepted state is saved separately from the old gradient.
    if accepted:
        _, _, perf = backward(out, n, model, path)
        timings.append(dict(state=str(path.relative_to(destination)), **perf))
    summary = dict(
        experimental=True,
        records=records,
        timings=timings,
        final=str(path.relative_to(destination)),
        final_metrics=numbers(out),
        accepted_updates=sum(v["status"] == "accepted_experimental" for v in records),
        interrupted_records=[
            str(f.relative_to(destination))
            for f in sorted(destination.glob("update_*/try_*/interrupted.json"))
        ],
        final_cross_check="not yet run",
        production_acceptance_gate="unchanged; not passed",
    )
    np.savez_compressed(
        destination / "refined_initial_state.npz",
        r=r.cpu().numpy(),
        k=k.cpu().numpy(),
        N0=n.detach().cpu().numpy(),
        logits=model.logits.detach().cpu().numpy(),
        C2=bk.C2,
        logits_anchor=n0.cpu().numpy(),
        active=model.active.cpu().numpy(),
    )
    save_json(destination / "summary.json", summary)
    print("FINISHED", summary["accepted_updates"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default="results/lightweight_bk_spectral_loss")
    p.add_argument("--updates", type=int, default=3)
    p.add_argument("--radius", type=float, default=2e-5)
    p.add_argument("--max-trials", type=int, default=3)
    p.add_argument("--final-check", action="store_true")
    p.add_argument(
        "--resume-baseline",
        action="store_true",
        help="Resume the identical saved baseline or accepted state and its own gradient",
    )
    a = p.parse_args()
    try:
        if a.final_check:
            final_review(a)
        else:
            run(a)
    except Exception:
        destination = ROOT / a.output
        destination.mkdir(parents=True, exist_ok=True)
        save_json(destination / "interrupted.json", dict(traceback=traceback.format_exc()))
        raise
