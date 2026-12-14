"""Run-only continuation of the existing Phase4 optimizer; unchanged losses/guards."""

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
    problem, source, layer, audit, metrics, updates, radius, path, archive, *, high=None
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
        source_checkpoint=str(SOURCE / "final.pt"),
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


def cheap_reasons(audit):
    reasons = []
    for name, value in audit["phase2_hard_residual_max"].items():
        if value > 0:
            reasons.append(name)
    if not audit["structure"]["passed"] or not audit["structure"]["gamma_conditions_pass"]:
        reasons.append("initial_gamma_structure")
    if not audit["input_domain"]["passed"]:
        reasons.append("source_input_domain")
    if audit["original_loss"] > run.CAP:
        reasons.append("original_loss_cap")
    if not audit.get("source_data_quality_pass", True):
        reasons.append("source_NC_or_charm_quality")
    if not audit["passed"] and not reasons:
        reasons.append("other_source_initial_guard")
    return reasons


def main(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (root / "input_provenance.json").exists():
        raise FileExistsError("Preserve existing continuation")
    start = time.perf_counter()
    old.write(root / "process.json", dict(pid=os.getpid(), status="running"))
    problem, bk, _, _ = run.setup()
    from src.feasible import assign, project_direction, vector

    source = torch.load(args.checkpoint, map_location=problem.r.device, weights_only=False)
    assert source["iteration"] == 31 and source["accepted"]
    assert source["controller"]["method"] == "existing reduced-QP"
    assert source["controller"]["metric"] == "network"
    assert not source["config"]["constraints"]["log_curvature"]["enabled"]
    assert source["spectral_constraint_config"] == run.constraint_config()
    assert "curve" not in source["calibration"] and "smoothness" not in source["calibration"]
    problem.model.load_state_dict(source["joint_state"], strict=True)
    problem.config = copy.deepcopy(source["config"])
    problem.model.log_c2.requires_grad_(False)
    problem.model.log_sigma0.requires_grad_(False)
    assert torch.equal(problem.model(problem.r).detach(), source["N0"])
    assert torch.equal(problem.r, source["r"]) and torch.equal(bk.k, source["k"])
    assert float(problem.model.c2().detach()) == source["C2"]
    assert abs(source["C2"] - 1.1043356525) < 1e-9
    layer = run.SixRapidityLoss(bk, problem)
    layer.calibration = copy.deepcopy(source["calibration"])
    assert layer.smooth_certificate is None
    radius = float(source["controller"]["next_trust_radius"])
    params = list(problem.net.parameters())
    initial_audit = run.initial_audit(problem)
    assert initial_audit["passed"] and initial_audit["chi2_cap_pass"]
    meta = dict(
        source=str(args.checkpoint),
        source_sha256=old.sha(args.checkpoint),
        source_commit="a6d3d7d",
        source_iteration=31,
        requested_effective_updates=args.updates,
        initial_C2=source["C2"],
        initial_sigma0=source["sigma0"],
        restored_optimizer_controller=source["controller"],
        restored_next_radius=radius,
        original_optimizer_archives_preserved=True,
        optimizer="existing stateless reduced-QP",
        loss_and_constraints_unchanged=True,
        smoothness_enabled=False,
        extra_phase3_curvature_required=False,
        MC=100000,
        seed=7,
        FP64=True,
        backward_mode="stage_cache",
        checkpoint_every=5,
        source_low_archive=source["primary_archive"],
        source_high_archive=source["high_budget_archive"],
    )
    old.write(root / "input_provenance.json", meta)
    torch.save(source, root / "source_iteration31.pt")
    old.write(root / "initial_audit.json", initial_audit)
    old.write(root / "initial_objectives.json", source["metrics"])
    shutil.copy2(__file__, root / "executed_driver.py")
    history = []
    trials = []
    gradient_records = []
    prepared = None
    metrics = copy.deepcopy(source["metrics"])
    audit = initial_audit
    archive = Path(source["primary_archive"])
    stop = "twenty_effective_updates_completed"
    for update in range(1, args.updates + 1):
        path = root / f"update_{update:02d}"
        path.mkdir()
        out, n, gradient = run.backward_point(problem, layer, path / "gradient", prepared)
        prepared = None
        if update == 1:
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
        gfile = path / "gradient/gradient.npz"
        g = np.load(gfile)
        original_gradient = torch.as_tensor(g["original"], device=gradient.device)
        binfo = json.loads((path / "gradient/backward.json").read_text())
        gradient_records.append(
            dict(
                update=update,
                gradient_iteration=31 + len(history),
                spectral_norm=float(gradient.norm()),
                original_norm=float(original_gradient.norm()),
                timing=binfo,
                gradient_file=str(gfile),
            )
        )
        old.write(root / "gradient_records.json", gradient_records)
        del out, n
        origin = vector(params).clone()
        parent_state = copy.deepcopy(problem.model.state_dict())
        parent_loss = audit["original_loss"]
        accepted = False
        t = time.perf_counter()
        for attempt in range(4):
            problem.model.load_state_dict(parent_state, strict=True)
            local_radius = radius * (0.5**attempt)
            proposed = -gradient / gradient.norm() * local_radius

            def constraints():
                hard = problem.protected_residuals(2)
                strict = problem.protected_residuals(3)["strict_decrease_Y0"]
                values = [
                    problem.optimization_domain_constraints(),
                    strict.topk(32).values,
                    (problem.data()[1] - run.CAP).reshape(1),
                ]
                values += [x.flatten().topk(min(32, x.numel())).values for x in hard.values()]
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
            candidate = path / f"candidate_{attempt + 1:02d}"
            candidate.mkdir()
            assign(params, origin + direction)
            sigma = profile_sigma(problem, *map(float, problem.model.log_bounds[1]))
            current_audit = run.initial_audit(problem)
            record = dict(
                update=update,
                iteration=31 + len(history) + 1,
                gradient_iteration=31 + len(history),
                attempt=attempt + 1,
                trust_radius=local_radius,
                actual_parameter_norm=float(direction.norm()),
                predicted_decrease=-float(gradient @ direction),
                predicted_original_decrease=-float(original_gradient @ direction),
                active_rows=active,
                initial=current_audit,
                sigma_profile=sigma,
                original_before=parent_loss,
                original_after=current_audit["original_loss"],
                gradient_norm=float(gradient.norm()),
                original_gradient_norm=float(original_gradient.norm()),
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
                    folder / f"iteration_{31 + len(history):03d}.pt",
                    archive,
                )
            old.write(root / "history.json", history)
            old.write(
                root / "status.json",
                dict(
                    status="running_experimental",
                    accepted_updates=len(history),
                    iteration=31 + len(history),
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
                31 + len(history),
                flush=True,
            )
            break
        if not accepted:
            problem.model.load_state_dict(parent_state, strict=True)
            stop = "four_consecutive_candidates_without_existing_componentwise_feasible_descent"
            break
    high = dict(executed=False, passed=False)
    if history:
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
            iteration=31 + len(history),
            stop=stop,
            original_loss=audit["original_loss"],
            spectral_loss=metrics["total_loss"],
            initial_original_loss=initial_audit["original_loss"],
            initial_metrics=source["metrics"],
            final_metrics=metrics,
            final_hard_audit=audit,
            high=high,
            BK_candidate_forwards=sum(r["BK_forward"] for r in trials),
            initial_gradient_forward=1,
            native_backwards=len(gradient_records),
            final_high_forwards=int(high["executed"]),
            total_seconds=time.perf_counter() - start,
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
    args = p.parse_args()
    try:
        main(args)
    except BaseException:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "failure.txt").write_text(traceback.format_exc())
        raise
