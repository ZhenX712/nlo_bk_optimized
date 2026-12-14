"""Iteration19 continuation: bounded C2 search before fixed-scalar NN gradients.

Reuse the existing search, physical guards, scalar profiling, reduced QP and
cached BK graph. No coupling derivative or extra high-budget validation block.
"""

import argparse
import copy
import fcntl
import json
import os
import shutil
import time
import traceback
from dataclasses import replace
from pathlib import Path

import phase4_network_finetuning as old
import phase4_y0_ordering as ordering
import torch
from phase4_alternating_scalars import (
    FixedScalarLoss,
    portable_checkpoint,
    search,
)
from phase4_joint_scalars import PhysicalLogModel, profile_sigma, scalar_values

from nlo_torch.spectral_refiner import DifferentiableBKSpectralLoss

SOURCE = ordering.OUTPUT.parent / "phase4_alternating_scalars"
OUTPUT = SOURCE.parent / "phase4_c2_priority"


def snapshot(problem, optimizer, source, layer, weight, step, iteration, checkpoint_path):
    saved = dict(
        format="joint_log_scalar_temporary",
        phase=4,
        iteration=iteration,
        config=source["config"],
        model_state=copy.deepcopy(problem.model.state_dict()),
        optimizer_state=copy.deepcopy(optimizer.state_dict()),
        weight=weight,
        step_norm=step,
        ordering_weights=layer.weights,
        active_pairs=layer.active,
        relative_gap=0.0,
        N0=problem.model(problem.r).detach().cpu(),
        r=problem.r.cpu(),
        k=layer.bk.k.cpu(),
        experimental=True,
        scalar_optimization="derivative-free C2; fixed scalar NN backward",
        historical_gradient_acceptance="unpassed_unchanged",
    )
    return portable_checkpoint(saved, source["format"], source_checkpoint=checkpoint_path)


def save_progress(root, blocks, **extra):
    old.write(root / "blocks.json", blocks)
    old.write(root / "status.json", dict(status="running_experimental", blocks=blocks, **extra))


def run(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (root / "input_provenance.json").exists():
        raise FileExistsError("Preserve existing experiments; choose a new output")
    started = time.perf_counter()
    old.write(root / "process.json", dict(pid=os.getpid(), status="starting"))
    problem, bk, _, meta = old.setup()
    source_path = args.source / "final.pt"
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    assert source["iteration"] == 19
    problem.model.load_state_dict(source["model_state"], strict=True)
    problem.model = PhysicalLogModel(problem.model)
    problem.model.load_state_dict(source["joint_state"], strict=True)
    problem.model.log_c2.requires_grad_(False)
    problem.model.log_sigma0.requires_grad_(False)
    assert scalar_values(problem)["C2"] == 0.6834567619188565
    assert sum(p.numel() for p in problem.net.parameters()) == 15914
    assert torch.equal(problem.r.cpu(), source["r"]) and torch.equal(bk.k.cpu(), source["k"])
    assert torch.equal(problem.model(problem.r).detach().cpu(), source["N0"])
    layer = FixedScalarLoss(
        bk,
        dict(active_pairs=source["active_pairs"], weights=source["ordering_weights"]),
        problem.model,
    )
    optimizer = torch.optim.SGD(problem.net.parameters(), lr=1.0, momentum=0.9)
    optimizer.load_state_dict(source["optimizer_state"])
    original_audit = old.initial_audit
    initial_audit = original_audit(problem)
    assert initial_audit["passed"] and initial_audit["chi2_cap_pass"]
    parent_history = json.loads((args.source / "network/history.json").read_text())
    archive = Path(parent_history[-1]["path"])
    baseline = json.loads((archive / "objectives.json").read_text())
    high_reference = json.loads((args.source / "final_500000/objectives.json").read_text())
    meta.update(
        source=str(source_path),
        source_sha256=old.sha(source_path),
        source_commit="3410c56",
        checkpoint_iteration=19,
        initial_scalars=scalar_values(problem),
        original_loss_cap=2.2999,
        search_deltas=[0.006, 0.012],
        third="expand to .024 only if both pass and improve; else bracket",
        C2_candidate_limit_per_block=3,
        max_search_blocks=args.max_blocks,
        max_network_updates=args.updates,
        first_network_updates=3,
        scheduling_efficiency_ratio=args.efficiency_ratio,
        source_low_archive=str(archive),
        source_high_archive=str(args.source / "final_500000"),
        fixed_during_network_backward=["C2", "sigma0"],
        fixed=[],
        C2_gradient_updates=0,
        C2_gradient_diagnostics=0,
        final_high_budget_limit=1,
    )
    old.write(root / "input_provenance.json", meta)
    old.write(root / "initial_audit.json", initial_audit)
    old.write(root / "initial_objectives.json", baseline)
    shutil.copy2(archive / "full_spectra.npz", root / "initial_full_spectra.npz")
    shutil.copy2(__file__, root / "executed_driver.py")
    torch.save(source, root / "source_iteration19.pt")
    profiles = []

    def profiled_audit(p):
        value = profile_sigma(p, *map(float, p.model.log_bounds[1]))
        value.update(**scalar_values(p))
        profiles.append(value)
        old.write(root / "sigma_profiles.json", profiles)
        return original_audit(p)

    original_progress = ordering.progress

    def current_progress(output, status, history, **extra):
        original_progress(output, status, history, **extra)
        report = output / "RUN_REPORT.md"
        report.write_text(
            report.read_text().replace(
                "Source: ec8bd20 phase4_cross_rapidity/final.pt; original C2/sigma0 fixed.",
                "Source: 3410c56 iteration19 continuation; bounded C2 search, fixed scalar NN VJP.",
            )
        )

    ordering.progress = current_progress
    weight, step = source["weight"], source["step_norm"]
    prepared = None
    blocks = []
    total_updates = 0
    iteration = 19
    any_spectral_update = False
    last_metrics = baseline
    last_checkpoint = source
    stop = "network_update_budget"
    try:
        for block_number in range(1, args.max_blocks + 1):
            path = root / f"block_{block_number:02d}"
            path.mkdir()
            block_start = time.perf_counter()
            block_source = snapshot(
                problem, optimizer, source, layer, weight, step, iteration, source_path
            )
            torch.save(block_source, path / "input.pt")
            record = dict(
                block=block_number,
                input_iteration=iteration,
                input_scalars=scalar_values(problem),
                input_metrics=last_metrics,
                input_original_loss=original_audit(problem)["original_loss"],
            )
            save_progress(root, blocks, active_block=block_number, phase="C2_search")
            search_start = time.perf_counter()
            prepared, choice = search(
                problem,
                layer,
                path,
                block_source,
                original_audit(problem),
                archive=archive,
                initial_deltas=(0.006, 0.012),
                adaptive=True,
                baseline_prepared=prepared,
            )
            search_seconds = time.perf_counter() - search_start
            candidates = json.loads((path / "C2_search.json").read_text())
            assert sum(r["BK_forward_executed"] for r in candidates) <= 3
            selected = choice["status"] == "selected_actual_C2_improvement"
            selected_metrics = choice["metrics"] if selected else last_metrics
            c2_gain = last_metrics["joint_spectral_loss"] - selected_metrics["joint_spectral_loss"]
            any_spectral_update |= selected
            if selected:
                archive = Path(choice["path"])
            record.update(
                C2_choice=choice,
                C2_search_s=search_seconds,
                C2_loss_decrease=c2_gain,
                C2_decrease_per_s=c2_gain / search_seconds,
                C2_forward_count=sum(r["BK_forward_executed"] for r in candidates),
                post_C2_original_loss=original_audit(problem)["original_loss"],
            )
            network_root = path / "network"
            network_root.mkdir()
            remaining = args.updates - total_updates
            requested = min(3, remaining) if block_number == 1 else remaining
            save_progress(
                root, blocks, active_block=block_number, phase="network", current_block=record
            )
            old.initial_audit = profiled_audit
            nn_start = time.perf_counter()
            try:
                prepared, history, last, weight, step, nn_stop = ordering.optimize(
                    problem,
                    layer,
                    dict(block_source, format="joint_log_scalar_temporary"),
                    optimizer,
                    network_root,
                    requested,
                    weight,
                    step,
                    prepared=prepared,
                )
            finally:
                old.initial_audit = original_audit
            nn_seconds = time.perf_counter() - nn_start
            if history:
                last_metrics = history[-1]["after"]
                archive = Path(history[-1]["path"])
                total_updates += len(history)
                iteration += len(history)
                any_spectral_update = True
            else:
                last_metrics = selected_metrics
            nn_gain = selected_metrics["joint_spectral_loss"] - last_metrics["joint_spectral_loss"]
            record.update(
                network_updates=len(history),
                network_s=nn_seconds,
                network_loss_decrease=nn_gain,
                network_decrease_per_s=nn_gain / nn_seconds,
                network_stop=nn_stop,
                output_iteration=iteration,
                output_metrics=last_metrics,
                output_scalars=scalar_values(problem),
                output_original_loss=original_audit(problem)["original_loss"],
                total_s=time.perf_counter() - block_start,
            )
            checkpoints = list(network_root.rglob("accepted.pt"))
            if (network_root / "last.pt").exists():
                checkpoints.append(network_root / "last.pt")
            for file in checkpoints:
                saved = torch.load(file, map_location="cpu", weights_only=False)
                torch.save(
                    portable_checkpoint(saved, source["format"], source_checkpoint=source_path),
                    file,
                )
            last_checkpoint = snapshot(
                problem, optimizer, source, layer, weight, step, iteration, source_path
            )
            last_checkpoint.update(
                row=dict(chi2=record["output_original_loss"], objectives=last_metrics),
                continuation_updates=total_updates,
            )
            torch.save(last_checkpoint, path / "accepted_state.pt")
            torch.save(last_checkpoint, root / "last.pt")
            blocks.append(record)
            old.write(path / "summary.json", record)
            save_progress(root, blocks, phase="block_complete", current_iteration=iteration)
            print("BLOCK_COMPLETE", old.jsonable(record), flush=True)
            if ordering.goal(last_metrics, layer):
                stop = "requested_spectral_goals_met"
                break
            if total_updates >= args.updates:
                break
            c2_rate = c2_gain / search_seconds
            nn_rate = nn_gain / nn_seconds
            continue_c2 = (
                selected and c2_gain > 0 and c2_rate > args.efficiency_ratio * max(nn_rate, 0.0)
            )
            scheduling = dict(
                block=block_number,
                C2_rate=c2_rate,
                network_rate=nn_rate,
                ratio=c2_rate / nn_rate if nn_rate > 0 else None,
                continue_C2=continue_c2,
                criterion=args.efficiency_ratio,
                physical_thresholds_unchanged=True,
            )
            old.write(path / "scheduling.json", scheduling)
            if not continue_c2:
                # Local C2 plateau: reuse accepted NN graph, no extra search.
                if nn_stop != "maximum_updates":
                    stop = "local_network_and_C2_search_stop"
                    break
                old.initial_audit = profiled_audit
                extra_start = time.perf_counter()
                try:
                    prepared, more, last, weight, step, nn_stop = ordering.optimize(
                        problem,
                        layer,
                        dict(block_source, format="joint_log_scalar_temporary"),
                        optimizer,
                        network_root,
                        requested + args.updates - total_updates,
                        weight,
                        step,
                        history=history,
                        prepared=prepared,
                    )
                finally:
                    old.initial_audit = original_audit
                # optimize mutates its history list; derive total from the input count.
                added = len(more) - record["network_updates"]
                total_updates += added
                iteration += added
                if more:
                    last_metrics = more[-1]["after"]
                    archive = Path(more[-1]["path"])
                record.update(
                    network_updates=len(more),
                    network_s=nn_seconds + time.perf_counter() - extra_start,
                    output_iteration=iteration,
                    output_metrics=last_metrics,
                    output_original_loss=original_audit(problem)["original_loss"],
                    network_stop=nn_stop,
                )
                record["network_loss_decrease"] = (
                    selected_metrics["joint_spectral_loss"] - last_metrics["joint_spectral_loss"]
                )
                record["network_decrease_per_s"] = (
                    record["network_loss_decrease"] / record["network_s"]
                )
                old.write(path / "summary.json", record)
                last_checkpoint = snapshot(
                    problem, optimizer, source, layer, weight, step, iteration, source_path
                )
                torch.save(last_checkpoint, root / "last.pt")
                stop = "network_dominant_continuation_finished"
                break
    finally:
        old.initial_audit = original_audit
        ordering.progress = original_progress
    for file in root.glob("block_*/network/**/accepted.pt"):
        saved = torch.load(file, map_location="cpu", weights_only=False)
        if "joint_state" not in saved:
            torch.save(
                portable_checkpoint(saved, source["format"], source_checkpoint=source_path), file
            )
    if total_updates < args.updates and stop == "network_update_budget":
        stop = "search_block_limit_or_local_network_stop"
    old.write(root / "blocks.json", blocks)
    final_audit = original_audit(problem)
    assert final_audit["passed"] and final_audit["chi2_cap_pass"]
    high_status = dict(executed=False, reason="no_effective_spectral_candidate")
    if any_spectral_update:
        save_progress(root, blocks, phase="single_final_500000_validation")
        high_bk = DifferentiableBKSpectralLoss(
            problem.r,
            bk.k,
            replace(bk.bk_config, MCINTPOINTS=500000),
            plan=bk.plan,
            seed=7,
            profile=True,
            backward_mode="stage_cache",
        )
        high = FixedScalarLoss(
            high_bk, dict(active_pairs=layer.active, weights=layer.weights), problem.model
        )
        with torch.no_grad():
            n = problem.model(problem.r)
            result = high(n)
            high_metrics = ordering.save_state(
                root / "final_500000", problem, result, n, final_audit, high
            )
        rejected, actual = ordering.rejection(
            high_reference,
            high_metrics,
            final_audit,
            initial_audit["original_loss"],
            final_audit["original_loss"],
            weight,
            layer,
        )
        high_status = dict(
            executed=True,
            passed=not rejected,
            reasons=rejected,
            actual_weighted_improvement=actual,
            before=high_reference,
            after=high_metrics,
            reference=str(args.source / "final_500000"),
        )
        old.write(root / "high_budget_validation.json", high_status)
        last_checkpoint = snapshot(
            problem, optimizer, source, layer, weight, step, iteration, source_path
        )
        last_checkpoint.update(
            final_500000=high_status,
            original_initial_audit=final_audit,
            row=dict(chi2=final_audit["original_loss"], objectives=last_metrics),
            sampling=dict(training_MC=100000, final_MC=500000, seed=7, maxy=10),
            source_sha256=meta["source_sha256"],
            blocks=blocks,
        )
        torch.save(last_checkpoint, root / "final.pt")
    old.write(
        root / "status.json",
        dict(
            status="complete_experimental",
            blocks=blocks,
            final_iteration=iteration,
            effective_network_updates=total_updates,
            stop=stop,
            final_scalars=scalar_values(problem),
            original_loss=final_audit["original_loss"],
            initial_hard_conditions=final_audit,
            final_low_objectives=last_metrics,
            final_low_archive=str(archive),
            final_high_budget=high_status,
            total_s=time.perf_counter() - started,
            total_C2_candidate_forwards=sum(r["C2_forward_count"] for r in blocks),
            C2_gradient_updates=0,
            C2_diagnostics=0,
            acceptance_gate="unpassed_unchanged",
        ),
    )
    old.write(root / "process.json", dict(pid=os.getpid(), status="finished"))
    print("COMPLETE", iteration, total_updates, scalar_values(problem), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--updates", type=int, default=5)
    parser.add_argument("--max-blocks", type=int, default=2)
    parser.add_argument("--efficiency-ratio", type=float, default=1.5)
    args = parser.parse_args()
    if not 3 <= args.updates <= 5 or not 1 <= args.max_blocks <= 2:
        parser.error("Use 3..5 network updates and 1..2 search blocks")
    try:
        run(args)
    except BaseException:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "failure.txt").write_text(traceback.format_exc())
        old.write(args.output / "status.json", dict(status="failed", error=traceback.format_exc()))
        raise
