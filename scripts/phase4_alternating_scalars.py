"""Bounded derivative-free C2 block, profiled sigma0, fixed-scalar NN refinement.

No coupling finite differences or mask diagnostics. At most three C2 candidate
flows. Reuse the archived iteration16 baseline and the selected live stage graph.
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

import numpy as np
import phase4_network_finetuning as old
import phase4_y0_ordering as ordering
import torch
from phase4_joint_scalars import JointLoss, PhysicalLogModel, profile_sigma, scalar_values

from nlo_torch.spectral_refiner import DifferentiableBKSpectralLoss

SOURCE = ordering.OUTPUT
ARCHIVE = SOURCE.parent / "phase4_joint_scalars/validation/stage_cache"
OUTPUT = SOURCE.parent / "phase4_alternating_scalars"


class FixedScalarLoss(JointLoss):
    def __init__(self, bk, config, model):
        super().__init__(bk, config)
        # Do not register the model twice. Scalars are frozen for every NN VJP.
        object.__setattr__(self, "fixed_model", model)

    def forward(self, n):
        # Immutable per-flow value: later C2 search trials cannot invalidate a
        # retained accepted graph's saved Tensor version. No C2 VJP is enabled.
        logc = self.fixed_model.log_c2.detach().clone()
        assert not logc.requires_grad
        return super().forward(n, log_c2=logc)


def set_scalars(problem, logc, logsigma):
    with torch.no_grad():
        problem.model.log_c2.copy_(problem.r.new_tensor(logc))
        problem.model.log_sigma0.copy_(problem.r.new_tensor(logsigma))


def legacy_from_joint(state):
    result = {
        key: value.detach().cpu().clone()
        for key, value in state.items()
        if key.startswith("amplitude_network.") or key in ("c2_range", "sigma0_range")
    }
    for name in ("c2", "sigma0"):
        value = state["log_" + name].detach().cpu().exp()
        bounds = state[name + "_range"].detach().cpu()
        result["raw_" + name] = ((value - bounds[0]) / (bounds[1] - value)).log()
    return result


def portable_checkpoint(saved, source_format, *, source_checkpoint=None):
    result = copy.deepcopy(saved)
    result["joint_state"] = result["model_state"]
    result["model_state"] = legacy_from_joint(result["joint_state"])
    result["format"] = source_format
    result["source_checkpoint"] = str(source_checkpoint or SOURCE / "final.pt")
    result["scalar_optimization"] = (
        "bounded forward-only C2; profiled sigma0; no coupling-gradient update"
    )
    result["C2"] = float(result["joint_state"]["log_c2"].detach().cpu().exp())
    result["sigma0"] = float(result["joint_state"]["log_sigma0"].detach().cpu().exp())
    return result


def next_adaptive_increment(records, initial=(0.006, 0.012)):
    """Third trial from actual acceptance/values; no numerical derivative."""
    if len(records) != 2:
        raise ValueError("Two initial candidate records required")
    good = [r for r in records if r["status"] == "accepted_C2_block"]
    if len(good) == 2 and (
        records[1]["after"]["joint_spectral_loss"] < records[0]["after"]["joint_spectral_loss"]
    ):
        return 2 * initial[1], "Both pass and larger increment improves; expand once"
    if not good:
        return initial[0] / 2, "Both fail; bisect between feasible parent and first failure"
    return sum(initial) / 2, "Bracket accepted/failing or nonimproving larger candidate"


def search(
    problem,
    layer,
    root,
    source,
    audit,
    *,
    archive=None,
    initial_deltas=(0.001, 0.003),
    adaptive=False,
    baseline_prepared=None,
):
    archive = ARCHIVE if archive is None else Path(archive)
    before = json.loads((archive / "objectives.json").read_text())
    archived = np.load(archive / "full_spectra.npz")
    n = problem.model(problem.r) if baseline_prepared is None else baseline_prepared[1]
    assert np.array_equal(n.detach().cpu().numpy(), archived["N0"])
    assert np.array_equal(layer.bk.k.cpu().numpy(), archived["k"])
    original_theta = {
        name: value.detach().clone() for name, value in problem.net.state_dict().items()
    }
    base_c = float(problem.model.log_c2)
    base_s = float(problem.model.log_sigma0)
    log_bounds = list(map(float, problem.model.log_bounds[1]))
    sig = profile_sigma(problem, *log_bounds)
    base_s = float(problem.model.log_sigma0)
    baseline_audit = old.initial_audit(problem)
    assert baseline_audit["passed"] and baseline_audit["chi2_cap_pass"]
    old.write(
        root / "baseline.json",
        dict(
            objectives=before,
            initial=baseline_audit,
            sigma_profile=sig,
            **scalar_values(problem),
            source_spectra=str(archive),
            no_new_baseline_BK=True,
        ),
    )
    np.savez_compressed(root / "baseline_full_spectra.npz", **dict(archived))
    records, selected = [], None
    deltas = list(initial_deltas)
    for index in range(3):
        if index == 2 and adaptive:
            delta, reason = next_adaptive_increment(records, tuple(deltas))
        elif index == 2:
            accepted = [r for r in records if r["status"] == "accepted_C2_block"]
            if len(accepted) == 2:
                delta = 0.006
                reason = "Both requested increases passed; bounded extension to +0.006"
            elif accepted:
                best_delta = min(accepted, key=lambda r: r["after"]["joint_spectral_loss"])[
                    "delta_log_c2"
                ]
                delta = 0.002 if best_delta == 0.001 else 0.004
                reason = "One requested increase passed; test nearby bounded increment"
            else:
                delta = 0.0003
                reason = "Requested increases failed protections; shrink once, then stop C2 search"
        else:
            delta, reason = deltas[index], "User-specified initial forward-only C2 candidate"
        path = root / f"C2_search/candidate_{index + 1:02d}"
        path.mkdir(parents=True)
        started = time.perf_counter()
        set_scalars(problem, base_c + delta, base_s)
        prof = profile_sigma(problem, *log_bounds)
        ca = old.initial_audit(problem)
        rec = dict(
            candidate=index + 1,
            delta_log_c2=delta,
            reason=reason,
            initial=ca,
            sigma_profile=prof,
            **scalar_values(problem),
            log_c2_gradient_used=False,
            network_updated=False,
        )
        if not (
            ca["passed"]
            and ca["chi2_cap_pass"]
            and bool((problem.model.scalar_constraints() <= 0).all())
        ):
            rec.update(
                status="rejected_cheap",
                reasons=["original_initial_data_or_scalar_bound"],
                BK_forward_executed=False,
            )
        else:
            out = layer(n)
            after = ordering.save_state(path, problem, out, n, ca, layer)
            rejected, actual = ordering.rejection(
                before,
                after,
                ca,
                baseline_audit["original_loss"],
                ca["original_loss"],
                source["weight"],
                layer,
            )
            for pair in layer.active:
                key = ordering.key(pair)
                if after["ordering"][key]["loss"] >= before["ordering"][key]["loss"]:
                    rejected.append(key + "_no_actual_sorting_improvement")
            rec.update(
                status="rejected_dynamic" if rejected else "accepted_C2_block",
                reasons=rejected,
                before=before,
                after=after,
                actual_weighted_improvement=actual,
                BK_forward_executed=True,
                timing=out.timing,
                coupling_binding=layer.bk._api.last_coupling_binding,
            )
            if not rejected and (
                selected is None
                or after["joint_spectral_loss"] < selected["metrics"]["joint_spectral_loss"]
            ):
                selected = dict(
                    prepared=(out, n),
                    metrics=after,
                    log_c2=float(problem.model.log_c2),
                    log_sigma0=float(problem.model.log_sigma0),
                    path=str(path),
                    candidate=index + 1,
                )
            else:
                del out
                gc.collect()
        rec["elapsed_s"] = time.perf_counter() - started
        records.append(rec)
        old.write(path / "decision.json", rec)
        old.write(root / "C2_search.json", records)
        print("C2_CANDIDATE", index + 1, old.jsonable(rec), flush=True)
    for name, value in problem.net.state_dict().items():
        assert torch.equal(value, original_theta[name])
    if selected is None:
        set_scalars(problem, base_c, base_s)
        prepared = baseline_prepared
        choice = dict(
            status="no_C2_candidate_passed_original_C2_retained", **scalar_values(problem)
        )
    else:
        set_scalars(problem, selected["log_c2"], selected["log_sigma0"])
        prepared = selected["prepared"]
        choice = {key: value for key, value in selected.items() if key != "prepared"}
        choice.update(status="selected_actual_C2_improvement", **scalar_values(problem))
    old.write(root / "C2_choice.json", choice)
    print("C2_CHOICE", old.jsonable(choice), flush=True)
    return prepared, choice


def run(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (root / "input_provenance.json").exists():
        raise FileExistsError("Preserve prior runs; use a new directory")
    started = time.perf_counter()
    old.write(root / "process.json", dict(pid=os.getpid(), status="starting"))
    problem, bk, _, metadata = old.setup()
    source = torch.load(SOURCE / "final.pt", map_location="cpu", weights_only=False)
    assert source["iteration"] == 16
    problem.model.load_state_dict(source["model_state"], strict=True)
    problem.model = PhysicalLogModel(problem.model)
    problem.model.log_c2.requires_grad_(False)
    problem.model.log_sigma0.requires_grad_(False)
    assert sum(p.numel() for p in problem.net.parameters()) == 15914
    layer = FixedScalarLoss(
        bk,
        dict(active_pairs=source["active_pairs"], weights=source["ordering_weights"]),
        problem.model,
    )
    optimizer = torch.optim.SGD(problem.net.parameters(), lr=1.0, momentum=0.9)
    optimizer.load_state_dict(source["optimizer_state"])
    metadata.update(
        source=str(SOURCE / "final.pt"),
        source_sha256=old.sha(SOURCE / "final.pt"),
        checkpoint_iteration=16,
        experimental=True,
        C2_search="derivative-free, at most 3 candidate dynamic forwards",
        sigma0="original-loss bounded profiling, original physical range",
        neural_parameters=15914,
        network_updates=args.updates,
        coupling_gradient_used=False,
        new_coupling_diagnostics=False,
        previous_failed_C2_validation_preserved=True,
        fixed=[],
        fixed_during_network_backward=["C2", "sigma0"],
        original_loss_cap=2.2999,
        relative_gap=0.0,
    )
    old.write(root / "input_provenance.json", metadata)
    shutil.copy2(__file__, root / "executed_driver.py")
    audit = old.initial_audit(problem)
    assert audit["passed"] and audit["chi2_cap_pass"]
    prepared, choice = search(problem, layer, root, source, audit)
    # Reuse the established network-only constrained loop. Sigma is profiled
    # before an audit; it is fixed throughout each original+BK combined reverse.
    original_audit = old.initial_audit
    profiles = []

    def profiled_audit(p):
        item = profile_sigma(p, *map(float, p.model.log_bounds[1]))
        item.update(**scalar_values(p))
        profiles.append(item)
        old.write(root / "sigma_profiles.json", profiles)
        return original_audit(p)

    old.initial_audit = profiled_audit
    original_progress = ordering.progress

    def current_progress(output, status, history, **extra):
        original_progress(output, status, history, **extra)
        report = output / "RUN_REPORT.md"
        text = report.read_text().replace(
            "Source: ec8bd20 phase4_cross_rapidity/final.pt; original C2/sigma0 fixed.",
            "Source: b14a280 phase4_y0_ordering/final.pt, iteration16. "
            "Forward-only C2 block; C2/sigma0 fixed during network backward.",
        )
        report.write_text(text)

    ordering.progress = current_progress
    network_root = root / "network"
    network_root.mkdir()
    try:
        prepared, history, last, weight, step, stop = ordering.optimize(
            problem,
            layer,
            dict(source, format="positive_adaptive_gamma_joint_log_scalar_temporary"),
            optimizer,
            network_root,
            args.updates,
            source["weight"],
            source["step_norm"],
            prepared=prepared,
        )
    finally:
        old.initial_audit = original_audit
        ordering.progress = original_progress
    checkpoints = list(network_root.rglob("accepted.pt"))
    if (network_root / "last.pt").exists():
        checkpoints.append(network_root / "last.pt")
    for path in checkpoints:
        saved = torch.load(path, map_location="cpu", weights_only=False)
        torch.save(portable_checkpoint(saved, source["format"]), path)
    if history:
        final = portable_checkpoint(last, source["format"])
        torch.save(final, root / "last.pt")
    else:
        final = dict(
            source,
            model_state=problem.model.legacy_state(),
            joint_state=copy.deepcopy(problem.model.state_dict()),
            optimizer_state=copy.deepcopy(optimizer.state_dict()),
            **scalar_values(problem),
        )
    effective = bool(history) or choice["status"] == "selected_actual_C2_improvement"
    final_audit = old.initial_audit(problem)
    if effective:
        # Only one final 500000/seed7 forward, no new seed or intermediate losses.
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
            hn = problem.model(problem.r)
            ho = high(hn)
            high_metrics = ordering.save_state(
                root / "final_500000", problem, ho, hn, final_audit, high
            )
        before_high = json.loads((SOURCE / "final_500000/objectives.json").read_text())
        reasons, actual = ordering.rejection(
            before_high,
            high_metrics,
            final_audit,
            audit["original_loss"],
            final_audit["original_loss"],
            weight,
            layer,
        )
        high_status = dict(
            passed=not reasons,
            reasons=reasons,
            actual_weighted_improvement=actual,
            reference=str(SOURCE / "final_500000"),
            before=before_high,
            after=high_metrics,
        )
        old.write(root / "high_budget_validation.json", high_status)
        final.update(
            final_500000=high_status,
            experimental=True,
            historical_gradient_acceptance="unpassed_unchanged",
            N0=hn.detach().cpu(),
            r=problem.r.cpu(),
            k=bk.k.cpu(),
            original_initial_audit=final_audit,
            source_sha256=metadata["source_sha256"],
            sampling=dict(training_MC=100000, final_MC=500000, seed=7, maxy=10),
            target_rapidities=bk.targets,
            last_gradient_reference_iteration=(
                source["iteration"] + len(history) - 1 if history else None
            ),
        )
        torch.save(final, root / "final.pt")
    else:
        high_status = dict(executed=False, reason="no_effective_spectral_candidate")
    old.write(
        root / "status.json",
        dict(
            status="complete_experimental",
            C2_choice=choice,
            network_effective_updates=len(history),
            network_stop=stop,
            final_scalars=scalar_values(problem),
            original_loss=final_audit["original_loss"],
            initial_hard_constraints=final_audit,
            final_high_budget=high_status,
            total_s=time.perf_counter() - started,
            C2_candidate_forward_count=sum(
                r["BK_forward_executed"] for r in json.loads((root / "C2_search.json").read_text())
            ),
            additional_C2_gradient_checks=0,
            acceptance_gate="unpassed_unchanged",
        ),
    )
    old.write(root / "process.json", dict(pid=os.getpid(), status="finished"))
    print("COMPLETE", len(history), scalar_values(problem), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--updates", type=int, default=3)
    args = parser.parse_args()
    try:
        run(args)
    except BaseException:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "failure.txt").write_text(traceback.format_exc())
        old.write(args.output / "status.json", dict(status="failed", error=traceback.format_exc()))
        raise
