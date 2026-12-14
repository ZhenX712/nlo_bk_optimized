"""Experimental cheap fit-margin/C2 cycles, one primary BK flow per cycle."""

import argparse
import copy
import fcntl
import os
import shutil
import time
import traceback
from dataclasses import replace
from pathlib import Path

import phase4_network_finetuning as old
import phase4_y0_ordering as ordering
import torch
from phase4_alternating_scalars import FixedScalarLoss, set_scalars
from phase4_c2_frozen import CheapFeasibility, local_interval
from phase4_c2_priority import snapshot
from phase4_fit_margin import OUTPUT as SOURCE
from phase4_fit_margin import CheapSearch, Metric
from phase4_joint_scalars import PhysicalLogModel, scalar_values

from nlo_torch.spectral_refiner import DifferentiableBKSpectralLoss

OUTPUT = SOURCE.parent / "phase4_margin_cycles"
CAP = 2.2999


def search_reserve(repeats, original_loss):
    """Numerical allowance plus a separate conservative search-budget reserve."""
    spread = max(repeats) - min(repeats)
    numerical = max(8 * spread, 1024 * torch.finfo(torch.float64).eps * max(1.0, abs(CAP)))
    budget = 0.01 * max(0.0, CAP - original_loss)
    return dict(
        repeat_spread=spread,
        numerical_allowance=numerical,
        recovered_budget_fraction=0.01,
        recovered_budget_reserve=budget,
        total=max(numerical, budget),
        search_loss_cap=CAP - max(numerical, budget),
        formal_loss_cap=CAP,
        scope="Search only; original formal audit unchanged",
    )


class ReservedFeasibility(CheapFeasibility):
    def __init__(self, problem, root, audit, reserve):
        super().__init__(problem, root, audit)
        self.reserve = reserve

    def __call__(self, logc):
        row = super().__call__(logc)
        if row["initial"]["original_loss"] > self.reserve["search_loss_cap"]:
            row["feasible"] = False
            if "internal_search_fit_reserve" not in row["reasons"]:
                row["reasons"].append("internal_search_fit_reserve")
        row["search_reserve"] = self.reserve
        old.write(self.root / "cheap_feasibility.json", self.records)
        return row


def profile_upper(problem, root, repeats):
    root.mkdir(parents=True, exist_ok=True)
    audit = old.initial_audit(problem)
    if not (audit["passed"] and audit["chi2_cap_pass"]):
        raise ValueError("Only fully audited initial states may be profiled")
    reserve = search_reserve(repeats, audit["original_loss"])
    cheap = ReservedFeasibility(problem, root, audit, reserve)
    center = float(problem.model.log_c2)
    started = time.perf_counter()
    # Only the increasing local branch is needed; physical scalar ranges remain unchanged.
    interval = local_interval(cheap, center, (center, cheap.bounds[1]))
    row = cheap(interval["upper"]["safe_log_c2"])
    result = dict(
        interval=interval,
        reserve=reserve,
        **scalar_values(problem),
        log_c2=float(problem.model.log_c2),
        log_sigma0=float(problem.model.log_sigma0),
        original_loss=row["initial"]["original_loss"],
        evaluations=len(cheap.records),
        seconds=time.perf_counter() - started,
    )
    old.write(root / "profile.json", result)
    return result


def implicit_upper_gradient(problem, root, repeats):
    """Cheap original-model implicit bound sensitivity, never a BK C2 derivative."""
    saved_c, saved_s = float(problem.model.log_c2), float(problem.model.log_sigma0)
    prof = profile_upper(problem, root, repeats)
    problem.model.log_c2.requires_grad_(True)
    try:
        _, loss, _, _ = problem.data()
        grads = torch.autograd.grad(loss, [*problem.net.parameters(), problem.model.log_c2])
        gc = grads[-1].detach()
        if not bool(torch.isfinite(gc)) or float(gc) <= 1e-10:
            raise RuntimeError("Cheap upper-bound fit derivative is not positive and resolved")
        gradient = old.flatten(grads[:-1]).detach() / gc
        old.write(
            root / "direction.json",
            dict(
                definition=(
                    "descent of -log(C2_upper): original-model dLoss/dtheta / dLoss/dlogC2"
                ),
                C2=prof["C2"],
                original_dLoss_dlogC2=float(gc),
                gradient_norm=float(gradient.norm()),
                real_BK_gradient_used=False,
            ),
        )
        return gradient
    finally:
        problem.model.log_c2.requires_grad_(False)
        set_scalars(problem, saved_c, saved_s)


def cheap_cycle(problem, current, optimizer, root, repeats):
    from src.feasible import assign

    started = time.perf_counter()
    for p in problem.net.parameters():
        p.requires_grad_(True)
    search = CheapSearch(problem, current, optimizer, root)
    network = Metric(problem, "network", root)
    for radius, safety in ((6.25e-5, 0.01), (1.25e-4, 0.02)):
        search.attempt(network, radius, safety)
    amplitude = Metric(problem, "amplitude", root)
    for radius in (1.25e-4, 2.5e-4, 5e-4):
        search.attempt(amplitude, radius, 0.01)
    for number, metric, radius in ((1, network, 1.25e-4), (2, amplitude, 2.5e-4)):
        if len(search.records) > 26:
            break
        assign(search.parameters, search.best)
        gradient = implicit_upper_gradient(problem, root / f"joint_direction_{number}", repeats)
        search.attempt(
            metric,
            radius,
            0.02,
            direction_gradient=gradient,
            direction_objective="negative_implicit_log_C2_upper",
        )
    feasible = [row for row in search.records if row["feasible"]]
    # Test all distinct joint-direction states plus the three best current-C2 fits.
    chosen = sorted(feasible, key=lambda row: row["actual_initial_audit"]["original_loss"])[:3]
    chosen += [
        r
        for r in feasible
        if r["predicted"]
        and r["predicted"].get("direction_objective") == "negative_implicit_log_C2_upper"
    ]
    chosen = list({row["index"]: row for row in chosen}.values())
    profiles = []
    base_c = current["C2"]
    for row in chosen:
        path = root / "cheap_candidates" / f"candidate_{row['index']:02d}"
        state = torch.load(path / "provisional.pt", map_location="cpu", weights_only=False)
        problem.model.load_state_dict(state["joint_state"], strict=True)
        result = profile_upper(
            problem, root / "profiles" / f"candidate_{row['index']:02d}", repeats
        )
        result.update(
            cheap_index=row["index"],
            checkpoint=str(path / "provisional.pt"),
            delta_C2=result["C2"] - base_c,
            parameter_norm=row["parameter_norm_from_source"],
            amplitude_norm=row["amplitude_norm_from_source"],
            direction_objective=(row["predicted"] or {}).get(
                "direction_objective", "original_data_loss"
            ),
        )
        profiles.append(result)
        old.write(root / "profiles.json", profiles)
    selected = max(profiles, key=lambda row: row["C2"]) if profiles else None
    record = dict(
        checks=len(search.records),
        feasible=len(feasible),
        best_original_loss=search.best_loss,
        source_original_loss=search.original_loss,
        selected=selected,
        seconds=time.perf_counter() - started,
        current_BK_gradient_computed=False,
        provisional_only=True,
    )
    old.write(root / "cheap_summary.json", record)
    print(
        "CHEAP_CYCLE",
        root.name,
        "checks",
        len(search.records),
        "loss",
        search.best_loss,
        "C2",
        selected["C2"] if selected else None,
        flush=True,
    )
    return selected, record


def save_checkpoint(
    problem, optimizer, source, layer, path, iteration, audit, metrics, *, high=None, accepted=False
):
    state = snapshot(
        problem,
        optimizer,
        source,
        layer,
        source["weight"],
        source["step_norm"],
        iteration,
        SOURCE / "final.pt",
    )
    state.update(
        original_initial_audit=audit,
        original_loss=audit["original_loss"],
        metrics=metrics,
        current_BK_gradient_computed=False,
        source_BK_gradients_used=False,
        gradients=None,
        gradient_reference=None,
        accepted=accepted,
        final_500000=high,
        high_budget_pending=high is None,
        optimizer_note="Original full SGD state retained; sequential QP, no SGD steps",
        sampling=dict(MC=100000, final_MC=500000, seed=7, maxy=10),
    )
    torch.save(state, path)
    return state


def run(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (root / "input_provenance.json").exists():
        raise FileExistsError("Preserve existing experiment; use a new output")
    start = time.perf_counter()
    old.write(root / "process.json", dict(pid=os.getpid(), status="running"))
    problem, bk, _, original_meta = old.setup()
    source = torch.load(args.source / "final.pt", map_location="cpu", weights_only=False)
    assert source["iteration"] == 22 and source["accepted"]
    problem.model.load_state_dict(source["model_state"], strict=True)
    problem.model = PhysicalLogModel(problem.model)
    problem.model.load_state_dict(source["joint_state"], strict=True)
    problem.model.log_c2.requires_grad_(False)
    problem.model.log_sigma0.requires_grad_(False)
    assert sum(p.numel() for p in problem.net.parameters()) == 15914
    assert torch.equal(problem.model(problem.r).detach().cpu(), source["N0"])
    assert torch.equal(problem.r.cpu(), source["r"]) and torch.equal(bk.k.cpu(), source["k"])
    optimizer = torch.optim.SGD(problem.net.parameters(), lr=1.0, momentum=0.9)
    optimizer.load_state_dict(source["optimizer_state"])
    layer = FixedScalarLoss(
        bk,
        dict(active_pairs=source["active_pairs"], weights=source["ordering_weights"]),
        problem.model,
    )
    current = source
    metrics = source["selected_candidate"]["after"]
    initial_metrics = copy.deepcopy(metrics)
    audit = old.initial_audit(problem)
    assert audit["passed"] and audit["chi2_cap_pass"]
    initial_audit = copy.deepcopy(audit)
    old.write(
        root / "input_provenance.json",
        dict(
            source=str(args.source / "final.pt"),
            source_sha256=old.sha(args.source / "final.pt"),
            source_commit="57dbc21",
            source_iteration=22,
            original_phase3_setup=original_meta,
            initial=scalar_values(problem),
            initial_low_archive=source["selected_candidate"]["path"],
            initial_high_archive=str(args.source / "final_500000"),
            max_cycles=5,
            target_rapidities=[2, 4, 6, 8, 10],
            samples=100000,
            seed=7,
            original_loss_cap=CAP,
            zero_margin=True,
            source_BK_gradient_used=False,
        ),
    )
    torch.save(source, root / "source_iteration22.pt")
    old.write(root / "initial_audit.json", audit)
    old.write(root / "initial_objectives.json", metrics)
    with torch.no_grad():
        repeats = [float(problem.data()[1]) for _ in range(8)]
    old.write(
        root / "original_loss_repeatability.json",
        dict(
            values=repeats,
            spread=max(repeats) - min(repeats),
            numerical_floor=search_reserve(repeats, CAP)["numerical_allowance"],
        ),
    )
    history = []
    trials = []
    stop = "five_cycle_budget"
    archive = Path(source["selected_candidate"]["path"])
    for cycle in range(1, 6):
        path = root / f"cycle_{cycle:02d}"
        path.mkdir()
        transaction = old.NetworkTransaction(problem.model, optimizer)
        t = time.perf_counter()
        selected, cheap = cheap_cycle(problem, current, optimizer, path, repeats)
        if selected is None or selected["delta_C2"] <= 1e-5:
            transaction.restore()
            stop = "cheap_C2_range_not_materially_expanded"
            old.write(path / "stop.json", dict(reason=stop, cheap=cheap))
            break
        state = torch.load(selected["checkpoint"], map_location="cpu", weights_only=False)
        problem.model.load_state_dict(state["joint_state"], strict=True)
        set_scalars(problem, selected["log_c2"], selected["log_sigma0"])
        problem.model.requires_grad_(False)
        trial_audit = old.initial_audit(problem)
        assert trial_audit["passed"] and trial_audit["chi2_cap_pass"]
        assert trial_audit["original_loss"] <= selected["reserve"]["search_loss_cap"]
        forward_start = time.perf_counter()
        with torch.no_grad():
            n = problem.model(problem.r)
            out = layer(n)
            after = ordering.save_state(path / "BK", problem, out, n, trial_audit, layer)
        reasons, actual = ordering.rejection(
            metrics,
            after,
            trial_audit,
            audit["original_loss"],
            trial_audit["original_loss"],
            source["weight"],
            layer,
        )
        row = dict(
            cycle=cycle,
            iteration=22 + len(history) + 1,
            **scalar_values(problem),
            initial=trial_audit,
            before=metrics,
            after=after,
            cheap=cheap,
            reasons=reasons,
            status="rejected_dynamic" if reasons else "accepted_low_pending_final_high",
            actual_weighted_improvement=actual,
            forward_seconds=time.perf_counter() - forward_start,
            seconds=time.perf_counter() - t,
            path=str(path / "BK"),
            coupling_binding=layer.bk._api.last_coupling_binding,
        )
        trials.append(row)
        old.write(path / "decision.json", row)
        old.write(root / "trials.json", trials)
        print(
            "CYCLE_BK",
            cycle,
            "C2",
            row["C2"],
            "loss",
            after["joint_spectral_loss"],
            "Y10neg",
            after["primary"]["negative_count"][-1],
            "rises",
            after["primary"]["rising_intervals"][-1],
            "reasons",
            reasons,
            flush=True,
        )
        del out
        if reasons:
            transaction.restore()
            stop = "candidate_failed_existing_spectral_protections"
            break
        metrics, audit, archive = after, trial_audit, path / "BK"
        history.append(row)
        current = save_checkpoint(
            problem, optimizer, source, layer, path / "state.pt", 22 + len(history), audit, metrics
        )
        torch.save(current, root / "last.pt")
        old.write(root / "history.json", history)
        old.write(
            root / "status.json",
            dict(
                status="running_experimental",
                accepted_low_cycles=len(history),
                current_iteration=22 + len(history),
                current_scalars=scalar_values(problem),
                last_joint_loss=metrics["joint_spectral_loss"],
                final_500000_pending=True,
            ),
        )
        if ordering.goal(metrics, layer):
            stop = "all_requested_zero_margin_goals_recovered"
            break
    high = dict(executed=False, passed=False)
    if history:
        final_bk = DifferentiableBKSpectralLoss(
            problem.r,
            bk.k,
            replace(bk.bk_config, MCINTPOINTS=500000),
            plan=bk.plan,
            seed=7,
            profile=True,
            backward_mode="stage_cache",
        )
        high_layer = FixedScalarLoss(
            final_bk, dict(active_pairs=layer.active, weights=layer.weights), problem.model
        )
        t = time.perf_counter()
        with torch.no_grad():
            n = problem.model(problem.r)
            out = high_layer(n)
            after = ordering.save_state(root / "final_500000", problem, out, n, audit, high_layer)
        reasons, actual = ordering.rejection(
            source["final_500000"]["after"],
            after,
            audit,
            initial_audit["original_loss"],
            audit["original_loss"],
            source["weight"],
            layer,
        )
        high = dict(
            executed=True,
            passed=not reasons,
            reasons=reasons,
            before=source["final_500000"]["after"],
            after=after,
            seconds=time.perf_counter() - t,
            actual_weighted_improvement=actual,
        )
        old.write(root / "high_budget_validation.json", high)
        save_checkpoint(
            problem,
            optimizer,
            source,
            layer,
            root / ("final.pt" if high["passed"] else "failed_high_budget_candidate.pt"),
            22 + len(history),
            audit,
            metrics,
            high=high,
            accepted=high["passed"],
        )
    old.write(
        root / "status.json",
        dict(
            status="complete_experimental",
            stop=stop,
            accepted_low_cycles=len(history),
            final_candidate_high_budget_pass=high["passed"],
            final_iteration=22 + len(history),
            final_scalars=scalar_values(problem),
            original_loss=audit["original_loss"],
            initial_hard_conditions=audit,
            initial_metrics=initial_metrics,
            final_metrics=metrics,
            final_low_archive=str(archive),
            high_budget=high,
            true_candidate_forwards=len(trials),
            high_budget_forwards=int(high["executed"]),
            BK_backwards=0,
            source_BK_gradient_used=False,
            total_seconds=time.perf_counter() - start,
            acceptance_gate="unpassed_unchanged",
            gradient_fallback="not required"
            if len(history) == 5 or ordering.goal(metrics, layer)
            else "cheap path stopped; no historical gradient used",
        ),
    )
    shutil.copy2(__file__, root / "executed_driver.py")
    old.write(root / "process.json", dict(pid=os.getpid(), status="finished"))
    print("COMPLETE", len(history), high["passed"], stop, flush=True)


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
        raise
