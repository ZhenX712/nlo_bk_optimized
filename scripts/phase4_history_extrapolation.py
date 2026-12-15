"""Constrained Phase4 continuation using measured joint checkpoint secants.

All native BK, loss terms, calibration and acceptance come from existing modules.
Only the candidate search and lazy fallback ordering are defined here.
"""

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

import continue_phase2_spectral_training as cont
import numpy as np
import phase2_spectral_restoration as run
import phase4_network_finetuning as old
import torch
from phase4_alternating_scalars import set_scalars
from phase4_fit_safety import candidates as gradient_candidates
from phase4_fit_safety import normal_candidates
from phase4_joint_scalars import profile_sigma

from nlo_torch.spectral_refiner import DifferentiableBKSpectralLoss


def state_vector(state, names):
    return torch.cat([state["amplitude_network." + name].reshape(-1) for name in names])


def identical(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(identical(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(identical(x, y) for x, y in zip(a, b))
    return a == b


def historical_direction(states, names):
    """One unit is one two-update historical cycle, not one checkpoint interval."""
    a, b, c = states
    assert [s["iteration"] for s in states] == [48, 53, 58]
    vectors = [state_vector(s["joint_state"], names) for s in states]
    first = (vectors[1] - vectors[0]) / 2.5
    second = (vectors[2] - vectors[1]) / 2.5
    direction = (first + second) / 2
    log_c = (c["joint_state"]["log_c2"] - a["joint_state"]["log_c2"]) / 5
    assert torch.isfinite(direction).all() and direction.norm() > 0
    return (
        direction.detach(),
        float(log_c),
        dict(
            unit="One mean two-update cycle across iterations48 to58",
            first_norm=float(first.norm()),
            second_norm=float(second.norm()),
            cosine=float(torch.nn.functional.cosine_similarity(first, second, dim=0)),
            network_norm=float(direction.norm()),
            delta_log_c2=float(log_c),
            sigma_policy="Existing bounded profiling at every candidate",
        ),
    )


def search_constraints(problem, margin):
    hard = problem.protected_residuals(2)
    strict = problem.protected_residuals(3)["strict_decrease_Y0"]
    parts = [
        problem.optimization_domain_constraints(),
        strict.topk(32).values,
        cont.fit_residuals(problem, total_margin=margin),
    ]
    parts += [v.flatten().topk(min(32, v.numel())).values for v in hard.values()]
    return torch.cat(parts)


def extrapolated_candidate(problem, parent, base_direction, base_log_c, alpha, root, radius):
    """Project the joint proposal at its new C2, then audit the nonlinear state."""
    from src.feasible import assign, project_direction, vector

    root.mkdir(parents=True)
    started = time.perf_counter()
    params = list(problem.net.parameters())
    problem.model.load_state_dict(parent)
    origin = vector(params).clone()
    n_before = problem.model(problem.r).detach()
    c_before = float(problem.model.log_c2)
    target = alpha * base_direction
    margin = 1e-5
    set_scalars(problem, c_before + alpha * base_log_c, float(parent["log_sigma0"]))
    rows = []
    failure = None
    sigma = profile_sigma(problem, *map(float, problem.model.log_bounds[1]))
    try:
        proposal = target
        # Sequential linearization also repairs the inexpensive nonlinear fit guard.
        for iteration in range(4):
            current = vector(params).clone()
            projected, active = project_direction(
                params,
                proposal,
                lambda: search_constraints(problem, margin),
                active_margin=0.1,
                inward_bias=0.02,
                solver="reduced_qp",
            )
            assign(params, current + projected)
            sigma = profile_sigma(problem, *map(float, problem.model.log_bounds[1]))
            audit = cont.initial_audit(problem)
            reasons = cont.cheap_reasons(audit)
            if bool((problem.model.scalar_constraints() > 0).any()):
                reasons.append("physical_scalar_bounds")
            delta = vector(params) - origin
            rows.append(
                dict(
                    relinearization=iteration,
                    active_rows=active,
                    initial=audit,
                    reasons=reasons,
                    correction_norm=float(projected.norm()),
                    actual_parameter_norm=float(delta.norm()),
                )
            )
            if not reasons and audit["original_loss"] <= run.CAP - margin:
                break
            # Closest feasible local correction. No old-C2 spectral gradient is used.
            proposal = torch.zeros_like(target)
        if reasons:
            failure = reasons
    except (RuntimeError, FloatingPointError) as error:
        failure = [type(error).__name__ + ": " + str(error)]
        audit = cont.initial_audit(problem)
    actual = vector(params) - origin
    n_after = problem.model(problem.r).detach()
    # Use the existing adaptive trust radius for the QP correction as well.
    # A separate two-proposal cap can otherwise reject feasible repaired steps.
    search_bound = max(radius, 2 * max(float(target.norm()), 1e-12))
    if float(actual.norm()) > search_bound:
        failure = (failure or []) + ["QP_correction_exceeds_adaptive_search_bound"]
    if not bool(torch.isfinite(actual).all()):
        failure = (failure or []) + ["nonfinite_candidate"]
    spec = dict(
        state=copy.deepcopy(problem.model.state_dict()),
        direction=actual,
        record=dict(
            kind="historical_joint_extrapolation",
            multiplier=alpha,
            delta_log_c2=alpha * base_log_c,
            C2=float(problem.model.c2()),
            sigma0=float(problem.model.sigma0()),
            fit_safety_margin=margin,
            trust_radius=search_bound,
            proposed_parameter_norm=float(target.norm()),
            actual_parameter_norm=float(actual.norm()),
            correction_from_historical_norm=float((actual - target).norm()),
            delta_N0_l2=float((n_after - n_before).norm()),
            delta_N0_linf=float((n_after - n_before).abs().max()),
            active_rows=rows[-1]["active_rows"] if rows else 0,
            initial=audit,
            sigma_profile=sigma,
            predicted_decrease=None,
            prediction_scope="Historical proposal requires actual dynamic BK verification",
            relinearizations=rows,
            reasons=failure or [],
            provisional=True,
            cheap_seconds=time.perf_counter() - started,
        ),
    )
    old.write(root / "cheap.json", spec["record"])
    torch.save(
        dict(
            joint_state=spec["state"],
            proposed_direction=target,
            corrected_direction=actual,
            provisional=True,
        ),
        root / "provisional.pt",
    )
    problem.model.load_state_dict(parent)
    return spec


def main(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (root / "input_provenance.json").exists() and not args.resume:
        raise FileExistsError("Preserve the existing experiment")
    if args.resume and (root / "status.json").exists():
        if json.loads((root / "status.json").read_text())["status"] == "complete_experimental":
            raise FileExistsError("This experiment has completed its final high-budget evaluation")
    started = time.perf_counter()
    resume_index = 1 + len(list(root.glob("resume[0-9][0-9].json")))
    old.write(root / "process.json", dict(pid=os.getpid(), status="running"))
    problem, bk, _, _ = run.setup()

    source = torch.load(args.checkpoint, map_location=problem.r.device, weights_only=False)
    assert source["accepted"] and source["iteration"] == 58
    assert source["spectral_constraint_config"] == run.constraint_config()
    problem.model.load_state_dict(source["joint_state"], strict=True)
    problem.config = copy.deepcopy(source["config"])
    assert not problem.config["constraints"]["log_curvature"]["enabled"]
    problem.model.log_c2.requires_grad_(False)
    problem.model.log_sigma0.requires_grad_(False)
    assert torch.equal(problem.model(problem.r).detach(), source["N0"])
    assert torch.equal(problem.r, source["r"]) and torch.equal(bk.k, source["k"])
    bk.bk_config = replace(bk.bk_config, C2=source["C2"])
    layer = run.SixRapidityLoss(bk, problem)
    layer.calibration = copy.deepcopy(source["calibration"])
    params = list(problem.net.parameters())
    names = [n for n, _ in problem.net.named_parameters()]
    assert sum(p.numel() for p in params) == 15914
    historical = [
        torch.load(p, map_location=problem.r.device, weights_only=False)
        for p in (args.history48, args.history53)
    ] + [source]
    for state in historical:
        assert state["config"] == source["config"]
        assert identical(state["calibration"], source["calibration"])
        assert state["spectral_constraint_config"] == source["spectral_constraint_config"]
        assert torch.equal(state["r"], source["r"]) and torch.equal(state["k"], source["k"])
    direction, log_c_step, direction_info = historical_direction(historical, names)
    first_audit = cont.initial_audit(problem)
    assert not cont.cheap_reasons(first_audit)
    meta = dict(
        source=str(args.checkpoint),
        source_sha256=old.sha(args.checkpoint),
        source_iteration=58,
        source_commit=args.source_commit,
        historical_checkpoints=[
            dict(path=str(p), sha256=old.sha(p))
            for p in (args.history48, args.history53, args.checkpoint)
        ],
        requested_effective_updates=args.updates,
        initial_C2=source["C2"],
        initial_sigma0=source["sigma0"],
        fit_limits=cont.fit_limits(problem),
        prior_fit_limits=cont.fit_limits(problem),
        explicit_three_fit_QP=True,
        fit_safety_margins=[],
        extrapolation_fit_margin=1e-5,
        source_low_archive=source["primary_archive"],
        source_high_archive=source["high_budget_archive"],
        direction_definition=direction_info,
        FP64=True,
        MC=100000,
        seed=7,
        backward_mode="stage_cache",
        exact_zero_skipping=True,
        reused_checkpoint_gradient=False,
        checkpoint_every=5,
        loss_and_acceptance_unchanged=True,
    )
    if args.resume:
        saved_meta = json.loads((root / "input_provenance.json").read_text())
        assert saved_meta == meta
    else:
        old.write(root / "input_provenance.json", meta)
        old.write(root / "active_config.json", problem.config)
        old.write(root / "initial_audit.json", first_audit)
        old.write(root / "initial_objectives.json", source["metrics"])
        shutil.copy2(args.checkpoint, root / "source_iteration58.pt")
        shutil.copytree(source["primary_archive"], root / "start")
        old.write(root / "run_runtime.json", dict(original_started_epoch=time.time()))
    for name in (
        "phase4_history_extrapolation.py",
        "phase4_fit_safety.py",
        "continue_phase2_spectral_training.py",
    ):
        prefix = f"executed_resume{resume_index:02d}_" if args.resume else "executed_"
        shutil.copy2(Path(__file__).with_name(name), root / (prefix + name))
    if not args.resume:
        torch.save(
            dict(direction=direction, delta_log_c2=log_c_step, info=direction_info),
            root / "history_direction.pt",
        )
    history, trials, grads = [], [], []
    metrics, audit = copy.deepcopy(source["metrics"]), first_audit
    archive = Path(source["primary_archive"])
    radius = source["controller"]["next_trust_radius"]
    next_alpha = 2.0
    stop = "twenty_effective_updates_completed"
    correction_mode = args.gradient_correction
    prepared = None
    resume_tag = ""
    if args.resume:
        history = json.loads((root / "history.json").read_text())
        trials = json.loads((root / "trials.json").read_text())
        grads = json.loads((root / "gradient_records.json").read_text())
        current = torch.load(root / "last.pt", map_location=problem.r.device, weights_only=False)
        assert current["iteration"] == 58 + len(history)
        assert identical(current["config"], source["config"])
        problem.model.load_state_dict(current["joint_state"])
        assert torch.equal(problem.model(problem.r).detach(), current["N0"])
        metrics, audit, archive = (
            current["metrics"],
            cont.initial_audit(problem),
            Path(current["primary_archive"]),
        )
        assert not cont.cheap_reasons(audit)
        radius = current["controller"]["next_trust_radius"]
        next_alpha = current["history_extrapolation_controller"]["next_multiplier"]
        correction_mode = correction_mode or current["history_extrapolation_controller"].get(
            "gradient_correction_mode", False
        )
        bk.bk_config = replace(bk.bk_config, C2=current["C2"])
        resume_tag = f"_resume{resume_index:02d}"
        old.write(
            root / f"resume{resume_index:02d}.json",
            dict(
                iteration=current["iteration"],
                checkpoint_sha256=old.sha(root / "last.pt"),
                reason=(
                    "Combine complementary history and current gradient QP directions"
                    if correction_mode
                    else "Use existing adaptive trust radius for repaired history steps"
                ),
                loss_and_physical_acceptance_unchanged=True,
            ),
        )
    else:
        old.write(root / "gradient_records.json", grads)
        old.write(root / "history.json", history)
        old.write(root / "trials.json", trials)
    print("RESTORED", source["iteration"], "DIRECTION", direction_info, flush=True)
    for update in range(len(history) + 1, args.updates + 1):
        path = root / f"update_{update:02d}{resume_tag}"
        path.mkdir()
        parent = copy.deepcopy(problem.model.state_dict())
        parent_fit = audit["original_loss"]
        t = time.perf_counter()
        accepted = False
        gradient = original_gradient = None

        def ensure_gradient():
            nonlocal gradient, original_gradient, prepared
            if gradient is not None:
                return
            if prepared is None:
                problem.model.load_state_dict(parent)
            else:
                assert identical(problem.model.state_dict(), parent)
            bk.bk_config = replace(bk.bk_config, C2=float(problem.model.c2()))
            matching = [
                g
                for g in grads
                if g["gradient_iteration"] == 58 + len(history)
                and g["timing"]["C2"] == float(problem.model.c2())
            ]
            if matching:
                cached = np.load(matching[-1]["gradient_file"])
                gradient = problem.r.new_tensor(cached["spectral"])
                original_gradient = problem.r.new_tensor(cached["original"])
                prepared = None
                return
            reused_graph = prepared is not None
            out, n, gradient = run.backward_point(problem, layer, path / "gradient", prepared)
            prepared = None
            npz = np.load(path / "gradient/gradient.npz")
            original_gradient = problem.r.new_tensor(npz["original"])
            info = json.loads((path / "gradient/backward.json").read_text())
            grads.append(
                dict(
                    update=update,
                    gradient_iteration=58 + len(history),
                    reused=False,
                    spectral_norm=float(gradient.norm()),
                    original_norm=float(original_gradient.norm()),
                    timing=info,
                    gradient_file=str(path / "gradient/gradient.npz"),
                    reused_accepted_graph=reused_graph,
                )
            )
            old.write(root / "gradient_records.json", grads)
            del out, n

        def specs():
            nonlocal gradient, original_gradient, prepared
            if not correction_mode:
                prepared = None
                for a in (next_alpha, next_alpha / 2, next_alpha / 4):
                    yield extrapolated_candidate(
                        problem,
                        parent,
                        direction,
                        log_c_step,
                        a,
                        path / f"extrapolate_{a:g}",
                        radius,
                    )
            ensure_gradient()
            if correction_mode:
                problem.model.load_state_dict(parent)
                normals = normal_candidates(
                    problem,
                    gradient,
                    original_gradient,
                    parent,
                    radius,
                    [1e-6, 1e-5],
                    path / "mixed_QP_probes",
                )
                if normals:
                    network_direction = normals[0]["direction"]
                    for weight in (1.0, 0.5, 0.25, 0.1, 2.0):
                        joint = network_direction + weight * 0.75 * direction
                        spec = extrapolated_candidate(
                            problem,
                            parent,
                            joint,
                            weight * 0.75 * log_c_step,
                            1.0,
                            path / f"mixed_{weight:g}",
                            radius,
                        )
                        spec["record"].update(
                            kind="gradient_corrected_history_QP",
                            history_weight=weight,
                            history_cycle_fraction=0.75 * weight,
                            original_network_QP_norm=float(network_direction.norm()),
                            current_network_gradient_used=True,
                        )
                        old.write(path / f"mixed_{weight:g}" / "cheap.json", spec["record"])
                        yield spec
            yield from gradient_candidates(
                problem,
                gradient,
                original_gradient,
                parent,
                radius,
                [1e-6, 1e-5],
                path / "fallback",
                recovery_enabled=True,
                tiny_threshold=0.001 * max(1.0, metrics["total_loss"]),
            )

        for attempt, spec in enumerate(specs(), 1):
            problem.model.load_state_dict(spec["state"], strict=True)
            record = dict(
                spec["record"],
                update=update,
                iteration=58 + update,
                attempt=attempt,
                gradient_iteration=None if gradient is None else 58 + len(history),
                gradient_norm=None if gradient is None else float(gradient.norm()),
                original_gradient_norm=None
                if original_gradient is None
                else float(original_gradient.norm()),
                original_before=parent_fit,
                original_after=spec["record"]["initial"]["original_loss"],
                predicted_original_decrease=None,
                fit_QP_rows=["NC", "charm", "total"],
            )
            candidate = path / f"candidate_{attempt:02d}"
            candidate.mkdir()
            reasons = list(record.get("reasons", [])) + cont.cheap_reasons(record["initial"])
            if reasons:
                record.update(status="rejected_cheap", reasons=reasons, BK_forward=False)
            else:
                ft = time.perf_counter()
                n = problem.model(problem.r)
                out = layer(n)
                old.sync()
                after = run.save_point(candidate, problem, out, n, record["initial"], layer)
                reasons = run.rejection(metrics, after, record["initial"])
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
                    both_losses_decreased=record["original_after"] < parent_fit,
                    fitting_conflict_within_existing_protection=record["original_after"]
                    > parent_fit,
                    coupling_binding=bk._api.last_coupling_binding,
                    peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                )
                print(
                    "CANDIDATE",
                    update,
                    attempt,
                    record["kind"],
                    record.get("multiplier"),
                    "C2",
                    float(problem.model.c2()),
                    "FIT",
                    record["original_after"],
                    "BK",
                    after["total_loss"],
                    "REASONS",
                    reasons,
                    flush=True,
                )
                # Reuse an accepted graph before the next cheap parameter mutation.
                if not reasons and correction_mode:
                    prepared = (out, n)
                del out, n
                gc.collect()
            trials.append(record)
            old.write(candidate / "decision.json", record)
            old.write(root / "trials.json", trials)
            if reasons:
                continue
            history.append(record)
            metrics, audit, archive = after, record["initial"], candidate
            radius = min(0.008, record["trust_radius"] * 1.5)
            if record["kind"] == "historical_joint_extrapolation":
                a = record["multiplier"]
                next_alpha = 3.0 if a == 2.0 else (4.0 if a >= 3.0 else 2.0)
            else:
                next_alpha = 2.0
            bk.bk_config = replace(bk.bk_config, C2=float(problem.model.c2()))
            accepted = True
            old.write(root / "history.json", history)
            targets = [root / "last.pt"]
            if update % 5 == 0:
                (root / "checkpoints").mkdir(exist_ok=True)
                targets.append(root / "checkpoints" / f"iteration_{58 + update:03d}.pt")
            for target in targets:
                saved = cont.save_state(
                    problem,
                    source,
                    layer,
                    audit,
                    metrics,
                    update,
                    radius,
                    target,
                    archive,
                    source_checkpoint=args.checkpoint,
                )
                saved["history_extrapolation_controller"] = dict(
                    next_multiplier=next_alpha,
                    base_direction=direction.detach().cpu(),
                    base_delta_log_c2=log_c_step,
                    fixed_historical_basis=[48, 53, 58],
                    fallback_method="existing reduced-QP with fit restoration",
                    gradient_correction_mode=correction_mode,
                )
                torch.save(saved, target)
            old.write(
                root / "status.json",
                dict(
                    status="running_experimental",
                    accepted_updates=update,
                    iteration=58 + update,
                    spectral_loss=metrics["total_loss"],
                    original_loss=audit["original_loss"],
                    C2=float(problem.model.c2()),
                    next_multiplier=next_alpha,
                    final_high_pending=True,
                ),
            )
            print("ACCEPTED", update, "OF", args.updates, "ITERATION", 58 + update, flush=True)
            break
        if not accepted:
            problem.model.load_state_dict(parent)
            stop = "historical_candidates_and_existing_gradient_restoration_failed"
            break
    high = dict(executed=False, passed=False)
    if history:
        prepared = None
        gc.collect()
        bk.bk_config = replace(bk.bk_config, C2=float(problem.model.c2()))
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
        audit = cont.initial_audit(problem)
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
        final_path = root / ("final.pt" if high["passed"] else "failed_high_budget_candidate.pt")
        state = cont.save_state(
            problem,
            source,
            layer,
            audit,
            metrics,
            len(history),
            radius,
            final_path,
            archive,
            high=high,
            source_checkpoint=args.checkpoint,
        )
        state["high_budget_archive"] = str(root / "final_500000")
        state["history_extrapolation_controller"] = dict(
            next_multiplier=next_alpha,
            base_direction=direction.detach().cpu(),
            base_delta_log_c2=log_c_step,
            fixed_historical_basis=[48, 53, 58],
            gradient_correction_mode=correction_mode,
        )
        torch.save(state, final_path)
    status = dict(
        status="complete_experimental",
        accepted_updates=len(history),
        requested_updates=args.updates,
        iteration=58 + len(history),
        stop=stop,
        original_loss=audit["original_loss"],
        spectral_loss=metrics["total_loss"],
        initial_original_loss=first_audit["original_loss"],
        initial_metrics=source["metrics"],
        final_metrics=metrics,
        final_hard_audit=audit,
        high=high,
        BK_candidate_forwards=sum(r["BK_forward"] for r in trials),
        initial_gradient_forward=0,
        gradient_forwards=sum(not g.get("reused_accepted_graph", False) for g in grads),
        native_backwards=len(grads),
        final_high_forwards=int(high["executed"]),
        total_seconds=(
            time.time()
            - json.loads((root / "run_runtime.json").read_text())["original_started_epoch"]
            if (root / "run_runtime.json").exists()
            else time.perf_counter() - started
        ),
        C2=float(problem.model.c2()),
        sigma0=float(problem.model.sigma0()),
        C2_search_blocks=sum(r["kind"] == "historical_joint_extrapolation" for r in history),
        final_low_archive=str(archive),
        fitting_conflict_steps=sum(
            r["fitting_conflict_within_existing_protection"] for r in history
        ),
        acceptance_gate="unpassed_unchanged",
    )
    old.write(root / "status.json", status)
    old.write(root / "process.json", dict(pid=os.getpid(), status="finished"))
    print("COMPLETE", len(history), stop, high["passed"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--history48", type=Path, required=True)
    parser.add_argument("--history53", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-commit", default="1956889")
    parser.add_argument("--updates", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--gradient-correction", action="store_true")
    args = parser.parse_args()
    try:
        main(args)
    except BaseException:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "failure.txt").write_text(traceback.format_exc())
        raise
