"""Continue the existing Phase4 optimizer with explicit, versioned fit limits."""

import argparse
import copy
import fcntl
import gc
import json
import os
import shutil
import time
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np
import phase2_spectral_restoration as run
import phase4_network_finetuning as old
import torch
from phase4_joint_scalars import profile_sigma

from nlo_torch.spectral_refiner import DifferentiableBKSpectralLoss

SOURCE = run.OUTPUT
OUTPUT = SOURCE.parent / "phase4_from_phase2_continued"


def save_state(
    problem,
    source,
    layer,
    audit,
    metrics,
    updates,
    radius,
    path,
    archive,
    *,
    high=None,
    source_checkpoint=None,
):
    decision = json.loads((archive / "decision.json").read_text())
    view = dict(
        source,
        optimizers=source["original_optimizers"],
        feasible_lbfgs=source["original_feasible_lbfgs"],
    )
    state = run.checkpoint(
        problem,
        view,
        layer,
        audit,
        metrics,
        updates,
        accepted=bool(high and high["passed"]),
        high=high,
    )
    state.update(
        source_checkpoint=str(source_checkpoint or SOURCE / "final.pt"),
        original_source_config=source["original_source_config"],
        spectral_constraint_config=source["spectral_constraint_config"],
        controller=dict(
            source["controller"],
            completed_updates=source["controller"]["completed_updates"] + updates,
            last_trust_radius=decision["trust_radius"],
            next_trust_radius=radius,
        ),
        primary_archive=str(archive),
        primary_replay_path=str(archive / "replay.pt"),
        optimizer_note=(
            "Resumed stateless reduced-QP and saved controller; source archives unchanged"
        ),
        fit_constraint_config=fit_limits(problem),
        optimization_controls=dict(
            fit_safety_margin=decision.get("fit_safety_margin", 0.0),
            fraction_to_boundary=decision.get("fraction_to_boundary", 1.0),
            kind=decision.get("kind", "spectral_QP"),
            formal_fit_caps=fit_limits(problem),
        ),
    )
    data = np.load(archive / "state.npz")
    full = np.load(archive / "full_spectra.npz")
    state.update(
        trajectory_y=torch.from_numpy(data["flow_y"].copy()),
        trajectory_N=torch.from_numpy(data["NrY"].copy()),
        spectra=torch.from_numpy(full["spectrum"].copy()),
        spectra_y=torch.from_numpy(full["y"].copy()),
    )
    torch.save(state, path)
    return state


def fit_limits(problem):
    return dict(
        NC=problem.config["constraints"]["NC_chi2_limit"],
        charm=problem.config["constraints"]["charm_chi2_limit"],
        total=run.CAP,
    )


def fit_residuals(problem, *, total_margin=0.0):
    """The same three physical fit values used by cheap and final acceptance."""
    _, total, nc, charm = problem.data()
    limits = fit_limits(problem)
    return torch.stack(
        (nc - limits["NC"], charm - limits["charm"], total - (limits["total"] - total_margin))
    )


def initial_audit(problem):
    audit = run.initial_audit(problem)
    limits = fit_limits(problem)
    audit.update(
        fit_limits=limits,
        fit_residuals={
            "NC": audit["NC"] - limits["NC"],
            "charm": audit["charm"] - limits["charm"],
            "total": audit["original_loss"] - limits["total"],
        },
    )
    return audit


def cheap_reasons(audit):
    reasons = []
    for name, value in audit["phase2_hard_residual_max"].items():
        if value > 0:
            reasons.append(name)
    for name, value in audit.get("phase3_additional_residual_max", {}).items():
        if name.startswith("strict_decrease_Y0") and value > 0:
            reasons.append(name)
    if not audit["structure"]["passed"] or not audit["structure"]["gamma_conditions_pass"]:
        reasons.append("initial_gamma_structure")
    if not audit["input_domain"]["passed"]:
        reasons.append("source_input_domain")
    if audit["original_loss"] > run.CAP:
        reasons.append("original_loss_cap")
    if not audit.get("source_data_quality_pass", True):
        reasons.append("source_NC_or_charm_quality")
    for key, value in audit.get("fit_residuals", {}).items():
        if not np.isfinite(value) or value > 0:
            reasons.append(f"{key}_fit_cap")
    if not audit["passed"] and not reasons:
        reasons.append("other_source_initial_guard")
    return reasons


def stalled_c2_search(problem, layer, root, before, radius):
    """Existing bounded three-trial scalar search, using unchanged six-slice guards."""
    from phase4_alternating_scalars import next_adaptive_increment, set_scalars

    parent = copy.deepcopy(problem.model.state_dict())
    base_c = float(problem.model.log_c2)
    base_s = float(problem.model.log_sigma0)
    records = []
    selected = None
    for index in range(3):
        if index < 2:
            delta, reason = (0.001, 0.003)[index], "Existing initial scalar-search increments"
        else:
            view = [
                dict(
                    status="accepted_C2_block" if not r["reasons"] else r["status"],
                    after={"joint_spectral_loss": r.get("after", {}).get("total_loss")},
                )
                for r in records
            ]
            delta, reason = next_adaptive_increment(view, (0.001, 0.003))
        path = root / f"candidate_{index + 1:02d}"
        path.mkdir(parents=True)
        # Network weights stay frozen during scalar search. Rewriting equal
        # weights would still invalidate a selected candidate's saved NN graph.
        set_scalars(problem, base_c + delta, base_s)
        started = time.perf_counter()
        bound_pass = bool((problem.model.scalar_constraints() <= 0).all())
        sigma = profile_sigma(problem, *map(float, problem.model.log_bounds[1]))
        audit = initial_audit(problem)
        reasons = cheap_reasons(audit)
        if not bound_pass:
            reasons.append("physical_scalar_bounds")
        record = dict(
            delta_log_c2=delta,
            C2=float(problem.model.c2()),
            sigma0=float(problem.model.sigma0()),
            search_reason=reason,
            initial=audit,
            sigma_profile=sigma,
            trust_radius=radius,
            actual_parameter_norm=0.0,
            C2_gradient_used=False,
            BK_forward=not reasons,
        )
        if not reasons:
            n = problem.model(problem.r)
            out = layer(n)
            old.sync()
            after = run.save_point(path, problem, out, n, audit, layer)
            reasons = run.rejection(before, after, audit)
            record.update(after=after, coupling_binding=layer.bk._api.last_coupling_binding)
            if not reasons and (
                selected is None or after["total_loss"] < selected["metrics"]["total_loss"]
            ):
                selected = dict(
                    prepared=(out, n),
                    metrics=after,
                    audit=audit,
                    archive=path,
                    state=copy.deepcopy(problem.model.state_dict()),
                )
            else:
                del out, n
                gc.collect()
        record.update(
            reasons=reasons,
            status="rejected" if reasons else "accepted_C2_block",
            seconds=time.perf_counter() - started,
        )
        records.append(record)
        old.write(path / "decision.json", record)
        old.write(root / "records.json", records)
        print("C2_STALL_SEARCH", index + 1, record["C2"], record["status"], reasons, flush=True)
    chosen = parent if selected is None else selected["state"]
    set_scalars(problem, float(chosen["log_c2"]), float(chosen["log_sigma0"]))
    for name, value in problem.net.state_dict().items():
        assert torch.equal(value, parent["amplitude_network." + name])
    return selected, records


def main(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (root / "input_provenance.json").exists() and not args.resume:
        raise FileExistsError("Preserve existing continuation")
    start = time.perf_counter()
    old.write(root / "process.json", dict(pid=os.getpid(), status="running"))
    problem, bk, _, _ = run.setup()
    from src.feasible import assign, project_direction, vector

    source = torch.load(args.checkpoint, map_location=problem.r.device, weights_only=False)
    assert source["accepted"]
    iteration0 = source["iteration"]
    assert source["controller"]["method"] == "existing reduced-QP"
    assert source["controller"]["metric"] == "network"
    assert not source["config"]["constraints"]["log_curvature"]["enabled"]
    assert source["spectral_constraint_config"] == run.constraint_config()
    assert "curve" not in source["calibration"] and "smoothness" not in source["calibration"]
    problem.model.load_state_dict(source["joint_state"], strict=True)
    problem.config = copy.deepcopy(source["config"])
    prior_fit = fit_limits(problem)
    if args.nc_limit is not None:
        problem.config["constraints"]["NC_chi2_limit"] = args.nc_limit
    assert problem.config["constraints"]["charm_chi2_limit"] == 3.0
    problem.model.log_c2.requires_grad_(False)
    problem.model.log_sigma0.requires_grad_(False)
    assert torch.equal(problem.model(problem.r).detach(), source["N0"])
    assert torch.equal(problem.r, source["r"]) and torch.equal(bk.k, source["k"])
    assert float(problem.model.c2().detach()) == source["C2"]
    bk.bk_config = replace(bk.bk_config, C2=source["C2"])
    layer = run.SixRapidityLoss(bk, problem)
    layer.calibration = copy.deepcopy(source["calibration"])
    assert layer.smooth_certificate is None
    radius = float(source["controller"]["next_trust_radius"])
    params = list(problem.net.parameters())
    first_audit = initial_audit(problem)
    assert first_audit["passed"] and first_audit["chi2_cap_pass"]
    meta = dict(
        source=str(args.checkpoint),
        source_sha256=old.sha(args.checkpoint),
        source_commit=args.source_commit,
        source_iteration=iteration0,
        requested_effective_updates=args.updates,
        initial_C2=source["C2"],
        initial_sigma0=source["sigma0"],
        restored_optimizer_controller=source["controller"],
        restored_next_radius=radius,
        original_optimizer_archives_preserved=True,
        optimizer="existing stateless reduced-QP",
        BK_loss_and_initial_constraints_unchanged=True,
        prior_fit_limits=prior_fit,
        fit_limits=fit_limits(problem),
        explicit_three_fit_QP=args.explicit_fit_qp,
        reused_checkpoint_gradient=args.reuse_checkpoint_gradient,
        smoothness_enabled=False,
        extra_phase3_curvature_required=False,
        MC=100000,
        seed=7,
        FP64=True,
        backward_mode="stage_cache",
        checkpoint_every=5,
        source_low_archive=source["primary_archive"],
        source_high_archive=source["high_budget_archive"],
        fit_safety_margins=args.fit_safety_margins,
        fit_recovery_enabled=args.fit_recovery,
        recovery_small_descent_relative=0.001,
        C2_on_stall=args.c2_on_stall,
    )
    if args.resume:
        saved_meta = json.loads((root / "input_provenance.json").read_text())
        for key in ("source_sha256", "source_iteration", "fit_limits", "fit_safety_margins"):
            assert saved_meta[key] == meta[key]
        meta = saved_meta
    else:
        old.write(root / "input_provenance.json", meta)
        shutil.copy2(args.checkpoint, root / f"source_iteration{iteration0}.pt")
        old.write(root / "active_config.json", problem.config)
        old.write(root / "initial_audit.json", first_audit)
        old.write(root / "initial_objectives.json", source["metrics"])
        shutil.copy2(__file__, root / "executed_driver.py")
    history = []
    trials = []
    gradient_records = []
    scalar_records = []
    scalar_blocks = 0
    prepared = None
    metrics = copy.deepcopy(source["metrics"])
    audit = first_audit
    archive = Path(source["primary_archive"])
    stop = "twenty_effective_updates_completed"
    last_recovery_update = -10
    resume_owner = None
    resume_tag = ""
    if args.resume:
        current = torch.load(root / "last.pt", map_location=problem.r.device, weights_only=False)
        history = json.loads((root / "history.json").read_text())
        trials = json.loads((root / "trials.json").read_text())
        gradient_records = json.loads((root / "gradient_records.json").read_text())
        assert current["iteration"] == iteration0 + len(history)
        assert current["config"] == problem.config
        problem.model.load_state_dict(current["joint_state"])
        assert torch.equal(problem.model(problem.r).detach(), current["N0"])
        assert torch.equal(current["r"], problem.r) and torch.equal(current["k"], bk.k)
        radius = current["controller"]["next_trust_radius"]
        metrics, archive = current["metrics"], Path(current["primary_archive"])
        audit = initial_audit(problem)
        assert not cheap_reasons(audit)
        ref = next(
            g
            for g in reversed(gradient_records)
            if g["gradient_iteration"] == current["iteration"]
            and g["timing"]["C2"] == current["C2"]
        )
        cached = np.load(ref["gradient_file"])
        resume_owner = dict(
            current,
            gradient_reference=ref,
            spectral_gradient=problem.r.new_tensor(cached["spectral"]),
            original_gradient=problem.r.new_tensor(cached["original"]),
        )
        bk.bk_config = replace(bk.bk_config, C2=current["C2"])
        previous = (
            json.loads((root / "resumes.json").read_text())
            if (root / "resumes.json").exists()
            else []
        )
        resume_tag = f"_resume_{len(previous) + 1:02d}"
        previous.append(
            dict(
                iteration=current["iteration"],
                checkpoint_sha256=old.sha(root / "last.pt"),
                gradient=ref,
                extra_BK_forward=0,
                extra_BK_backward=0,
                search_priority="Prioritize fit restoration when predicted descent is tiny",
            )
        )
        old.write(root / "resumes.json", previous)
        shutil.copy2(__file__, root / f"executed_driver{resume_tag}.py")
        shutil.copy2(
            Path(__file__).with_name("phase4_fit_safety.py"),
            root / f"executed_fit_safety{resume_tag}.py",
        )
        last_recovery_update = max(
            (r["update"] for r in trials if r.get("kind") == "joint_fit_restoration"), default=-10
        )
        print("RESUMED_COMPLETE_STATE_AND_MATCHED_GRADIENT", current["iteration"], flush=True)
    while len(history) < args.updates:
        update = len(history) + 1
        suffix = resume_tag + ("" if scalar_blocks == 0 else f"_c2_{scalar_blocks:02d}")
        path = root / f"update_{update:02d}{suffix}"
        path.mkdir()
        reused = resume_owner is not None or (
            update == 1 and args.reuse_checkpoint_gradient and scalar_blocks == 0
        )
        if reused:
            owner = source if resume_owner is None else resume_owner
            ref = owner["gradient_reference"]
            assert ref["gradient_iteration"] == iteration0 + len(history)
            assert ref["timing"]["C2"] == owner["C2"]
            gfile = Path(ref["gradient_file"])
            g = np.load(gfile)
            assert list(g["parameter_names"]) == [
                name for name, _ in problem.net.named_parameters()
            ]
            gradient = owner["spectral_gradient"].clone()
            original_gradient = owner["original_gradient"].clone()
            assert torch.equal(gradient, torch.as_tensor(g["spectral"], device=gradient.device))
            assert torch.equal(
                original_gradient, torch.as_tensor(g["original"], device=gradient.device)
            )
            torch.testing.assert_close(
                problem.data()[1].detach(),
                gradient.new_tensor(owner["original_initial_audit"]["original_loss"]),
                rtol=1e-12,
                atol=1e-12,
            )
            saved_loss = layer.terms(owner["spectra"])[0]
            torch.testing.assert_close(
                saved_loss, gradient.new_tensor(metrics["total_loss"]), rtol=1e-12, atol=1e-12
            )
            binfo = dict(
                reused_from=ref,
                forward_seconds=0.0,
                backward_seconds=0.0,
                original_norm=float(original_gradient.norm()),
                spectral_norm=float(gradient.norm()),
                peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                C2=owner["C2"],
            )
            baseline = root / "start"
            if not baseline.exists():
                shutil.copytree(source["primary_archive"], baseline)
            old.write(
                root / f"gradient_reuse{resume_tag}.json",
                dict(
                    passed=True,
                    source_checkpoint_sha256=meta["source_sha256"],
                    gradient_iteration=ref["gradient_iteration"],
                    gradient_checkpoint_sha256=(
                        old.sha(root / "last.pt") if resume_tag else meta["source_sha256"]
                    ),
                    exact_network=True,
                    exact_N0=True,
                    exact_C2=True,
                    exact_grid=True,
                    exact_calibration=True,
                    exact_spectral_policy=True,
                    unchanged_BK_gradient_problem=True,
                    changed_fit_limit_only=prior_fit != fit_limits(problem),
                    BK_forward=0,
                    BK_backward=0,
                ),
            )
            print(
                "REUSED_MATCHED_GRADIENT",
                ref["gradient_iteration"],
                float(gradient.norm()),
                flush=True,
            )
            resume_owner = None
        else:
            out, n, gradient = run.backward_point(problem, layer, path / "gradient", prepared)
            gfile = path / "gradient/gradient.npz"
            g = np.load(gfile)
            original_gradient = torch.as_tensor(g["original"], device=gradient.device)
            binfo = json.loads((path / "gradient/backward.json").read_text())
        prepared = None
        if update == 1 and not reused and scalar_blocks == 0:
            torch.testing.assert_close(
                out.spectra.detach(), source["spectra"], rtol=1e-10, atol=1e-12
            )
            torch.testing.assert_close(
                out.total_loss.detach(),
                out.total_loss.new_tensor(metrics["total_loss"]),
                rtol=1e-10,
                atol=1e-12,
            )
            run.save_point(root / "start", problem, out, n, audit, layer)
        gradient_records.append(
            dict(
                update=update,
                gradient_iteration=iteration0 + len(history),
                reused=reused,
                spectral_norm=float(gradient.norm()),
                original_norm=float(original_gradient.norm()),
                timing=binfo,
                gradient_file=str(gfile),
            )
        )
        old.write(root / "gradient_records.json", gradient_records)
        if not reused:
            del out, n
        origin = vector(params).clone()
        parent_state = copy.deepcopy(problem.model.state_dict())
        parent_loss = audit["original_loss"]
        accepted = False
        t = time.perf_counter()
        if args.fit_safety_margins:
            from phase4_fit_safety import candidates

            tiny_prior = bool(history) and (
                history[-1]["actual_decrease"] < 0.001 * max(1.0, metrics["total_loss"])
            )
            stream = candidates(
                problem,
                gradient,
                original_gradient,
                parent_state,
                radius,
                args.fit_safety_margins,
                path,
                recover_first=tiny_prior and update - last_recovery_update >= 5,
                recovery_enabled=args.fit_recovery,
                tiny_threshold=0.001 * max(1.0, metrics["total_loss"]),
            )
        else:
            stream = [None] * 4
        for attempt, spec in enumerate(stream):
            problem.model.load_state_dict(parent_state, strict=True)
            if spec is None:
                local_radius = radius * (0.5**attempt)
                proposed = -gradient / gradient.norm() * local_radius

                def constraints():
                    hard = problem.protected_residuals(2)
                    strict = problem.protected_residuals(3)["strict_decrease_Y0"]
                    values = [
                        problem.optimization_domain_constraints(),
                        strict.topk(32).values,
                        fit_residuals(problem)
                        if args.explicit_fit_qp
                        else (problem.data()[1] - run.CAP).reshape(1),
                    ]
                    values += [v.flatten().topk(min(32, v.numel())).values for v in hard.values()]
                    return torch.cat(values)

                direction, active = project_direction(
                    params,
                    proposed,
                    constraints,
                    active_margin=0.1,
                    inward_bias=0.02,
                    solver="reduced_qp",
                )
                direction *= min(1.0, local_radius / max(float(direction.norm()), 1e-300))
                assign(params, origin + direction)
                sigma = profile_sigma(problem, *map(float, problem.model.log_bounds[1]))
                current_audit = initial_audit(problem)
                predicted = -float(gradient @ direction)
                search_metadata = {}
            else:
                problem.model.load_state_dict(spec["state"], strict=True)
                direction = spec["direction"]
                search_metadata = dict(spec["record"])
                local_radius = search_metadata["trust_radius"]
                active = search_metadata["active_rows"]
                sigma = search_metadata["sigma_profile"]
                current_audit = search_metadata["initial"]
                predicted = search_metadata["predicted_decrease"]
                if search_metadata["kind"] == "joint_fit_restoration":
                    last_recovery_update = update
            candidate = path / f"candidate_{attempt + 1:02d}"
            candidate.mkdir()
            record = dict(
                search_metadata,
                update=update,
                iteration=iteration0 + len(history) + 1,
                gradient_iteration=iteration0 + len(history),
                attempt=attempt + 1,
                trust_radius=local_radius,
                actual_parameter_norm=float(direction.norm()),
                predicted_decrease=predicted,
                predicted_original_decrease=-float(original_gradient @ direction),
                active_rows=active,
                initial=current_audit,
                sigma_profile=sigma,
                original_before=parent_loss,
                original_after=current_audit["original_loss"],
                gradient_norm=float(gradient.norm()),
                original_gradient_norm=float(original_gradient.norm()),
                fit_QP_rows=["NC", "charm", "total"] if args.explicit_fit_qp else ["total"],
            )
            reasons = cheap_reasons(current_audit)
            if reasons:
                record.update(status="rejected_cheap", reasons=reasons, BK_forward=False)
                trials.append(record)
                old.write(candidate / "decision.json", record)
                old.write(root / "trials.json", trials)
                print("REJECT_CHEAP", update, attempt + 1, reasons, flush=True)
                continue
            ft = time.perf_counter()
            n = problem.model(problem.r)
            out = layer(n)
            old.sync()
            after = run.save_point(candidate, problem, out, n, current_audit, layer)
            reasons = run.rejection(metrics, after, current_audit)
            record.update(
                status="rejected_dynamic" if reasons else "accepted_low_pending_final_high",
                reasons=reasons,
                BK_forward=True,
                before=metrics,
                after=after,
                path=str(candidate),
                forward_seconds=time.perf_counter() - ft,
                update_seconds=time.perf_counter() - t,
                actual_decrease=metrics["total_loss"] - after["total_loss"],
                both_losses_decreased=current_audit["original_loss"] < parent_loss,
                fitting_conflict_within_existing_protection=current_audit["original_loss"]
                > parent_loss,
                coupling_binding=bk._api.last_coupling_binding,
            )
            trials.append(record)
            old.write(candidate / "decision.json", record)
            old.write(root / "trials.json", trials)
            print(
                "CANDIDATE",
                update,
                attempt + 1,
                "iteration",
                record["iteration"],
                "original",
                record["original_after"],
                "spectral",
                after["total_loss"],
                "reasons",
                reasons,
                flush=True,
            )
            if reasons:
                del out, n
                gc.collect()
                continue
            history.append(record)
            metrics = after
            audit = current_audit
            archive = candidate
            prepared = (out, n)
            accepted = True
            radius = min(0.008, local_radius * 1.5)
            bk.bk_config = replace(bk.bk_config, C2=float(problem.model.c2()))
            save_state(
                problem,
                source,
                layer,
                audit,
                metrics,
                len(history),
                radius,
                root / "last.pt",
                archive,
                source_checkpoint=args.checkpoint,
            )
            if len(history) % 5 == 0:
                folder = root / "checkpoints"
                folder.mkdir(exist_ok=True)
                save_state(
                    problem,
                    source,
                    layer,
                    audit,
                    metrics,
                    len(history),
                    radius,
                    folder / f"iteration_{iteration0 + len(history):03d}.pt",
                    archive,
                    source_checkpoint=args.checkpoint,
                )
            old.write(root / "history.json", history)
            old.write(
                root / "status.json",
                dict(
                    status="running_experimental",
                    accepted_updates=len(history),
                    iteration=iteration0 + len(history),
                    original_loss=audit["original_loss"],
                    spectral_loss=metrics["total_loss"],
                    next_radius=radius,
                    final_high_pending=True,
                ),
            )
            print(
                "ACCEPTED",
                len(history),
                "of",
                args.updates,
                "iteration",
                iteration0 + len(history),
                flush=True,
            )
            break
        if not accepted:
            problem.model.load_state_dict(parent_state, strict=True)
            if args.c2_on_stall and scalar_blocks == 0:
                selected, scalar_records = stalled_c2_search(
                    problem, layer, root / "C2_after_stall", metrics, radius
                )
                scalar_blocks += 1
                if selected is not None:
                    prepared = selected["prepared"]
                    metrics, audit, archive = (
                        selected["metrics"],
                        selected["audit"],
                        selected["archive"],
                    )
                    bk.bk_config = replace(bk.bk_config, C2=float(problem.model.c2()))
                    continue
            stop = (
                "all_margin_rays_and_joint_recovery_candidates_failed"
                if args.fit_safety_margins
                else "four_consecutive_candidates_without_existing_componentwise_feasible_descent"
            )
            break
    high = dict(executed=False, passed=False)
    if history or any(not r["reasons"] for r in scalar_records):
        if prepared is not None:
            del prepared
        if "out" in locals():
            del out
        if "n" in locals():
            del n
        gc.collect()
        hb = DifferentiableBKSpectralLoss(
            problem.r,
            bk.k,
            replace(bk.bk_config, MCINTPOINTS=500000),
            plan=bk.plan,
            seed=7,
            profile=True,
            backward_mode="stage_cache",
        )
        hl = run.SixRapidityLoss(hb, problem)
        hl.calibration = copy.deepcopy(layer.calibration)
        audit = initial_audit(problem)
        ft = time.perf_counter()
        with torch.no_grad():
            n = problem.model(problem.r)
            out = hl(n)
            after = run.save_point(root / "final_500000", problem, out, n, audit, hl)
        before = source["final_500000"]["after"]
        reasons = run.rejection(before, after, audit)
        high = dict(
            executed=True,
            passed=not reasons,
            reasons=reasons,
            before=before,
            after=after,
            seconds=time.perf_counter() - ft,
            reference=source["high_budget_archive"],
        )
        old.write(root / "high_budget_validation.json", high)
        state = save_state(
            problem,
            source,
            layer,
            audit,
            metrics,
            len(history),
            radius,
            root / ("final.pt" if high["passed"] else "failed_high_budget_candidate.pt"),
            archive,
            high=high,
            source_checkpoint=args.checkpoint,
        )
        state["high_budget_archive"] = str(root / "final_500000")
        torch.save(
            state, root / ("final.pt" if high["passed"] else "failed_high_budget_candidate.pt")
        )
    old.write(
        root / "status.json",
        dict(
            status="complete_experimental",
            accepted_updates=len(history),
            requested_updates=args.updates,
            iteration=iteration0 + len(history),
            stop=stop,
            original_loss=audit["original_loss"],
            spectral_loss=metrics["total_loss"],
            initial_original_loss=first_audit["original_loss"],
            initial_metrics=source["metrics"],
            final_metrics=metrics,
            final_hard_audit=audit,
            high=high,
            BK_candidate_forwards=sum(r["BK_forward"] for r in trials),
            C2_search_forwards=sum(r["BK_forward"] for r in scalar_records),
            C2_search_blocks=scalar_blocks
            + len(list(root.glob("update_*/fit_recovery/cheap_recovery.json"))),
            fit_recovery_blocks=len(list(root.glob("update_*/fit_recovery/cheap_recovery.json"))),
            initial_gradient_forward=int(not args.reuse_checkpoint_gradient),
            native_backwards=sum(not g["reused"] for g in gradient_records),
            final_high_forwards=int(high["executed"]),
            total_seconds=(
                time.time()
                - json.loads((root / "run_runtime.json").read_text())["original_started_epoch"]
                if (root / "run_runtime.json").exists()
                else time.perf_counter() - start
            ),
            C2=float(problem.model.c2().detach()),
            sigma0=float(problem.model.sigma0().detach()),
            final_low_archive=str(archive),
            fitting_conflict_steps=sum(
                r["fitting_conflict_within_existing_protection"] for r in history
            ),
            acceptance_gate="unpassed_unchanged",
        ),
    )
    old.write(root / "process.json", dict(pid=os.getpid(), status="finished"))
    print("COMPLETE", len(history), stop, high["passed"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=SOURCE / "final.pt")
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--updates", type=int, default=20)
    p.add_argument("--source-commit", default="a6d3d7d")
    p.add_argument("--nc-limit", type=float)
    p.add_argument("--explicit-fit-qp", action="store_true")
    p.add_argument("--reuse-checkpoint-gradient", action="store_true")
    p.add_argument("--c2-on-stall", action="store_true")
    p.add_argument("--fit-safety-margins", type=float, nargs="+", default=[])
    p.add_argument("--fit-recovery", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    try:
        main(args)
    except BaseException:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "failure.txt").write_text(traceback.format_exc())
        raise
