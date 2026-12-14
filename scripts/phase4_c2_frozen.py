"""Frozen iteration21 network: profiled feasible C2 interval, <=2x3 real flows.

Only the original cheap DIS objective is used to locate local feasible bounds.
BK, Filon, initial guards and spectral protections reuse existing definitions.
No BK backward or coupling derivative. Optional NN probe is cheap and virtual.
"""

import argparse
import copy
import fcntl
import json
import math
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
from phase4_alternating_scalars import FixedScalarLoss, next_adaptive_increment, set_scalars
from phase4_c2_priority import snapshot
from phase4_joint_scalars import PhysicalLogModel, profile_sigma, scalar_values

from nlo_torch.spectral_refiner import DifferentiableBKSpectralLoss

SOURCE = ordering.OUTPUT.parent / "phase4_c2_priority"
OUTPUT = SOURCE.parent / "phase4_c2_frozen"


def local_interval(evaluate, center, bounds, *, step=0.012, tolerance=1e-7):
    """Checked local connected branch, not a global continuum certificate."""
    if not evaluate(center)["feasible"]:
        raise ValueError("Current checkpoint must be feasible")
    result = {}
    for name, sign, edge in (("lower", -1.0, bounds[0]), ("upper", 1.0, bounds[1])):
        good = center
        bad = None
        stride = step
        for _ in range(16):
            trial = max(edge, center - stride) if sign < 0 else min(edge, center + stride)
            if not evaluate(trial)["feasible"]:
                bad = trial
                break
            good = trial
            if trial == edge:
                break
            stride *= 2
        if bad is not None:
            while abs(bad - good) > tolerance:
                mid = (bad + good) / 2
                if evaluate(mid)["feasible"]:
                    good = mid
                else:
                    bad = mid
        width = 0.0 if bad is None else abs(bad - good)
        safe = good if bad is None else good - sign * 4 * width
        if not evaluate(safe)["feasible"]:
            safe = (good + center) / 2
            if not evaluate(safe)["feasible"]:
                raise RuntimeError("Cheap local branch not resolved; no BK candidate")
        result[name] = dict(
            feasible_log_c2=good,
            infeasible_log_c2=bad,
            safe_log_c2=safe,
            C2=math.exp(good),
            safe_C2=math.exp(safe),
            bracket_width=width,
            boundary_reason="physical_range" if bad is None else evaluate(bad)["reasons"],
        )
    result.update(
        center_log_c2=center,
        step=step,
        tolerance=tolerance,
        scope="Expanded and bisected checked local branch; every BK candidate is checked again",
        internal_inset="Four measured log-C2 bracket widths; formal cap unchanged",
    )
    return result


class CheapFeasibility:
    def __init__(self, problem, root, static_audit):
        self.problem, self.root, self.static = problem, root, static_audit
        self.sigma_start = float(problem.model.log_sigma0)
        self.bounds = list(map(float, problem.model.log_bounds[0]))
        self.sigma_bounds = list(map(float, problem.model.log_bounds[1]))
        self.records = []
        self.cache = {}

    def __call__(self, logc):
        key = float(logc)
        if key in self.cache:
            rec = self.cache[key]
            set_scalars(self.problem, key, rec["log_sigma0"])
            return rec
        started = time.perf_counter()
        if not self.bounds[0] <= key <= self.bounds[1]:
            raise ValueError("C2 request outside the original physical range")
        set_scalars(self.problem, key, self.sigma_start)
        prof = profile_sigma(self.problem, *self.sigma_bounds)
        with torch.no_grad():
            _, chi, nc, charm = self.problem.data()
            domain = self.problem.input_domain()
            audit = copy.deepcopy(self.static)
            audit.update(
                original_loss=float(chi),
                NC=float(nc),
                charm=float(charm),
                input_domain=domain,
                chi2_cap_pass=bool(torch.isfinite(chi)) and float(chi) <= 2.2999,
                passed=self.static["passed"] and domain["passed"],
            )
            reasons = []
            if not audit["chi2_cap_pass"]:
                reasons.append("original_loss_cap")
            if not audit["passed"]:
                reasons.append("initial_or_input_domain_guard")
            if not bool((self.problem.model.scalar_constraints() <= 0).all()):
                reasons.append("physical_scalar_bounds")
        rec = dict(
            index=len(self.records) + 1,
            log_c2=key,
            log_sigma0=float(self.problem.model.log_sigma0),
            **scalar_values(self.problem),
            feasible=not reasons,
            reasons=reasons,
            initial=audit,
            sigma_profile=prof,
            seconds=time.perf_counter() - started,
            static_initial_guards_reused=True,
            BK_forward_executed=False,
        )
        self.records.append(rec)
        self.cache[key] = rec
        old.write(self.root / "cheap_feasibility.json", self.records)
        return rec


def virtual_network_probe(problem, optimizer, root, step):
    """One cheap data-descent QP with every original Y0 curvature row included."""
    from src.feasible import assign, project_direction, vector
    from src.spectral_policy import settings as spectral_settings

    path = root / "cheap_network_probe"
    path.mkdir()
    saved = old.NetworkTransaction(problem.model, optimizer)
    params = list(problem.net.parameters())
    started = time.perf_counter()
    flags = [p.requires_grad for p in params]
    try:
        for p in params:
            p.requires_grad_(True)
        _, loss, _, _ = problem.data()
        gradient = old.flatten(torch.autograd.grad(loss, params)).detach()
        parent = vector(params).clone()
        radius = step
        proposed = -gradient * (radius / max(float(gradient.norm()), 1e-300))
        rows = {}

        def constraints():
            values = problem.protected_residuals(3)
            topk = spectral_settings(problem.config)["projection_topk"]
            parts = [problem.optimization_domain_constraints()]
            for name, value in values.items():
                flat = value.flatten()
                if name.startswith("log_curvature_"):
                    parts.append(flat)
                    rows[name] = dict(
                        total=flat.numel(),
                        near_active=int((flat.detach() > -0.1).sum()),
                        maximum=float(flat.detach().max()),
                    )
                else:
                    parts.append(flat.topk(min(topk, flat.numel())).values)
            return torch.cat(parts)

        direction, active = project_direction(
            params, proposed, constraints, active_margin=0.1, inward_bias=0.02, solver="reduced_qp"
        )
        direction *= min(1.0, radius / max(float(direction.norm()), 1e-300))
        assign(params, parent + direction)
        candidate = old.initial_audit(problem)
        result = dict(
            status="virtual_only_no_network_update",
            objective="original data loss only",
            working_set_curvature=rows,
            active_rows=active,
            trust_radius=radius,
            actual_step=float(direction.norm()),
            predicted_original_decrease=-float(gradient @ direction),
            original_before=float(loss.detach()),
            original_after=candidate["original_loss"],
            initial=candidate,
            passed_initial_and_cap=candidate["passed"] and candidate["chi2_cap_pass"],
            BK_spectral_change="not evaluated; no current BK gradient used",
            BK_forward_count=0,
            BK_backward_count=0,
            accepted=False,
            seconds=time.perf_counter() - started,
        )
        np.savez_compressed(
            path / "direction.npz",
            original_gradient=gradient.cpu(),
            parameter_delta=direction.cpu(),
        )
        old.write(path / "result.json", result)
        print("VIRTUAL_NETWORK_PROBE", old.jsonable(result), flush=True)
    finally:
        saved.restore()
        for p, flag in zip(params, flags, strict=True):
            p.requires_grad_(flag)


def run(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (root / "input_provenance.json").exists():
        raise FileExistsError("Preserve existing run")
    started = time.perf_counter()
    old.write(root / "process.json", dict(pid=os.getpid(), status="starting"))
    problem, bk, _, meta = old.setup()
    source_path = args.source / "final.pt"
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    assert source["iteration"] == 21
    problem.model.load_state_dict(source["model_state"], strict=True)
    problem.model = PhysicalLogModel(problem.model)
    problem.model.load_state_dict(source["joint_state"], strict=True)
    problem.model.requires_grad_(False)
    assert scalar_values(problem)["C2"] == 0.7170627787883473
    with torch.no_grad():
        n = problem.model(problem.r)
    assert torch.equal(n.cpu(), source["N0"])
    assert torch.equal(problem.r.cpu(), source["r"]) and torch.equal(bk.k.cpu(), source["k"])
    frozen_state = {
        name: value.detach().clone() for name, value in problem.net.state_dict().items()
    }
    optimizer = torch.optim.SGD(problem.net.parameters(), lr=1.0, momentum=0.9)
    optimizer.load_state_dict(source["optimizer_state"])
    initial = old.initial_audit(problem)
    assert initial["passed"] and initial["chi2_cap_pass"]
    prior = json.loads((args.source / "status.json").read_text())
    archive = Path(prior["final_low_archive"])
    metrics = json.loads((archive / "objectives.json").read_text())
    before_high = json.loads((args.source / "final_500000/objectives.json").read_text())
    layer = FixedScalarLoss(
        bk,
        dict(active_pairs=source["active_pairs"], weights=source["ordering_weights"]),
        problem.model,
    )
    meta.update(
        source=str(source_path),
        source_sha256=old.sha(source_path),
        source_commit="56b10e4",
        checkpoint_iteration=21,
        initial_scalars=scalar_values(problem),
        network_frozen=True,
        fixed=["network parameters", "N0", "C2 physical range", "sigma0 physical range"],
        optimized_scalars=["C2 (forward-only)", "sigma0 (bounded original loss)"],
        source_low_archive=str(archive),
        source_high_archive=str(args.source / "final_500000"),
        initial_deltas=[0.012, 0.024],
        max_blocks=2,
        max_true_forwards_per_block=3,
        original_loss_cap=2.2999,
        network_updates=0,
        BK_backwards=0,
        C2_gradient_updates=0,
        coupling_diagnostics=0,
        final_high_budget_limit=1,
        relative_gap=0.0,
    )
    old.write(root / "input_provenance.json", meta)
    old.write(root / "initial_audit.json", initial)
    old.write(root / "initial_objectives.json", metrics)
    shutil.copy2(archive / "full_spectra.npz", root / "initial_full_spectra.npz")
    shutil.copy2(__file__, root / "executed_driver.py")
    torch.save(source, root / "source_iteration21.pt")
    cheap = CheapFeasibility(problem, root, initial)
    original_log = float(problem.model.log_c2)
    interval = local_interval(cheap, original_log, cheap.bounds)
    old.write(root / "local_feasible_interval.json", interval)
    cheap(original_log)
    print("LOCAL_FEASIBLE_INTERVAL", old.jsonable(interval), flush=True)
    blocks = []
    stop = "two_search_block_budget"
    changed = False
    spectral_upper = None
    for block_index in (1, 2):
        path = root / f"block_{block_index:02d}"
        path.mkdir()
        base = float(problem.model.log_c2)
        base_record = cheap(base)
        before = metrics
        safe_upper = interval["upper"]["safe_log_c2"]
        resolution = max(8 * interval["upper"]["bracket_width"], 32 * math.ulp(base))
        if safe_upper - base <= resolution:
            stop = "profiled_fit_boundary_resolution_reached"
            break
        block_start = time.perf_counter()
        candidates = []
        selected = None
        for slot in range(3):
            desired = (
                (0.012, 0.024)[slot]
                if slot < 2
                else next_adaptive_increment(candidates, (0.012, 0.024))[0]
            )
            requested = base + desired
            target = min(requested, safe_upper)
            if spectral_upper is not None and target >= spectral_upper:
                target = (base + spectral_upper) / 2
            tested = [r["log_c2"] for r in candidates]
            if target - base <= resolution or any(abs(target - x) <= resolution for x in tested):
                stop = "no_resolved_new_C2_candidate_within_feasible_bracket"
                break
            entry = cheap(target)
            if not entry["feasible"]:
                raise RuntimeError("Resolved cheap-safe candidate failed; do not execute BK")
            full_audit = old.initial_audit(problem)
            assert full_audit["passed"] and full_audit["chi2_cap_pass"]
            trial_path = path / f"candidate_{slot + 1:02d}"
            trial_path.mkdir()
            t = time.perf_counter()
            with torch.no_grad():
                out = layer(n)
                after = ordering.save_state(trial_path, problem, out, n, full_audit, layer)
            rejected, actual = ordering.rejection(
                before,
                after,
                full_audit,
                base_record["initial"]["original_loss"],
                entry["initial"]["original_loss"],
                source["weight"],
                layer,
            )
            for pair in layer.active:
                name = ordering.key(pair)
                if after["ordering"][name]["loss"] >= before["ordering"][name]["loss"]:
                    rejected.append(name + "_no_actual_sorting_improvement")
            record = dict(
                block=block_index,
                candidate=slot + 1,
                requested_delta_log_c2=desired,
                actual_delta_log_c2=target - base,
                log_c2=target,
                log_sigma0=entry["log_sigma0"],
                **scalar_values(problem),
                range_clipped=target != requested,
                status="rejected_dynamic" if rejected else "accepted_C2_block",
                reasons=rejected,
                initial=full_audit,
                before=before,
                after=after,
                actual_weighted_improvement=actual,
                timing=out.timing,
                seconds=time.perf_counter() - t,
                BK_forward_executed=True,
                coupling_binding=layer.bk._api.last_coupling_binding,
            )
            if rejected:
                spectral_upper = target if spectral_upper is None else min(spectral_upper, target)
            elif (
                selected is None
                or after["joint_spectral_loss"] < selected["after"]["joint_spectral_loss"]
            ):
                selected = record
                selected["path"] = str(trial_path)
            candidates.append(record)
            old.write(trial_path / "decision.json", record)
            old.write(path / "candidates.json", candidates)
            print("C2_CANDIDATE", old.jsonable(record), flush=True)
            del out
        if selected is None:
            cheap(base)
            stop = "no_protected_actual_spectral_improvement"
            blocks.append(
                dict(
                    block=block_index,
                    input_C2=math.exp(base),
                    selected=None,
                    true_forwards=len(candidates),
                    before=before,
                    after=before,
                    actual_spectral_decrease=0.0,
                    seconds=time.perf_counter() - block_start,
                )
            )
            old.write(root / "blocks.json", blocks)
            break
        cheap(selected["log_c2"])
        metrics = selected["after"]
        archive = Path(selected["path"])
        changed = True
        block = dict(
            block=block_index,
            input_C2=math.exp(base),
            selected=selected,
            true_forwards=len(candidates),
            before=before,
            after=metrics,
            actual_spectral_decrease=before["joint_spectral_loss"] - metrics["joint_spectral_loss"],
            seconds=time.perf_counter() - block_start,
        )
        blocks.append(block)
        old.write(path / "summary.json", block)
        old.write(root / "blocks.json", blocks)
        state = snapshot(
            problem,
            optimizer,
            source,
            layer,
            source["weight"],
            source["step_norm"],
            21,
            source_path,
        )
        state.update(network_frozen=True, network_updates=0, C2_blocks=len(blocks))
        torch.save(state, path / "accepted_state.pt")
        torch.save(state, root / "last.pt")
        old.write(
            root / "status.json",
            dict(status="running_experimental", phase="C2_search", blocks=blocks),
        )
        if ordering.goal(metrics, layer):
            stop = "requested_spectral_goals_recovered"
            break
    for name, value in problem.net.state_dict().items():
        assert torch.equal(value, frozen_state[name])
    assert torch.equal(problem.model(problem.r).detach().cpu(), source["N0"])
    if interval["upper"]["safe_log_c2"] - float(problem.model.log_c2) <= max(
        8 * interval["upper"]["bracket_width"], 32 * math.ulp(float(problem.model.log_c2))
    ):
        stop = "profiled_fit_boundary_resolution_reached"
    if stop in (
        "profiled_fit_boundary_resolution_reached",
        "no_protected_actual_spectral_improvement",
    ):
        virtual_network_probe(problem, optimizer, root, source["step_norm"])
    final_audit = old.initial_audit(problem)
    assert final_audit["passed"] and final_audit["chi2_cap_pass"]
    assert torch.equal(problem.model(problem.r).detach().cpu(), source["N0"])
    high_status = dict(executed=False, reason="no_effective_C2_candidate")
    if changed:
        old.write(
            root / "status.json",
            dict(status="running_experimental", phase="single_final_500000", blocks=blocks),
        )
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
        rejected, actual = ordering.rejection(
            before_high,
            high_metrics,
            final_audit,
            initial["original_loss"],
            final_audit["original_loss"],
            source["weight"],
            layer,
        )
        high_status = dict(
            executed=True,
            passed=not rejected,
            reasons=rejected,
            before=before_high,
            after=high_metrics,
            actual_weighted_improvement=actual,
            reference=str(args.source / "final_500000"),
        )
        old.write(root / "high_budget_validation.json", high_status)
        final = snapshot(
            problem,
            optimizer,
            source,
            layer,
            source["weight"],
            source["step_norm"],
            21,
            source_path,
        )
        final.update(
            network_frozen=True,
            network_updates=0,
            C2_blocks=blocks,
            original_initial_audit=final_audit,
            row=dict(chi2=final_audit["original_loss"], objectives=metrics),
            final_500000=high_status,
            source_sha256=meta["source_sha256"],
            sampling=dict(training_MC=100000, final_MC=500000, seed=7, maxy=10),
            source_gradients=source.get("gradients"),
            source_gradient_reference=source.get("gradient_reference"),
            source_gradient_matches_final_coupling=(source["C2"] == scalar_values(problem)["C2"]),
            current_BK_gradient_computed=False,
        )
        torch.save(final, root / "final.pt")
    old.write(
        root / "status.json",
        dict(
            status="complete_experimental",
            iteration=21,
            network_frozen=True,
            network_updates=0,
            blocks=blocks,
            local_interval=interval,
            final_scalars=scalar_values(problem),
            original_loss=final_audit["original_loss"],
            initial_hard_conditions=final_audit,
            final_low_objectives=metrics,
            final_low_archive=str(archive),
            final_high_budget=high_status,
            true_C2_forwards=sum(r["true_forwards"] for r in blocks),
            BK_backwards=0,
            C2_gradient_updates=0,
            stop=stop,
            total_s=time.perf_counter() - started,
            acceptance_gate="unpassed_unchanged",
        ),
    )
    old.write(root / "process.json", dict(pid=os.getpid(), status="finished"))
    print("COMPLETE", old.jsonable(scalar_values(problem)), stop, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    try:
        run(args)
    except BaseException:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "failure.txt").write_text(traceback.format_exc())
        old.write(args.output / "status.json", dict(status="failed", error=traceback.format_exc()))
        raise
