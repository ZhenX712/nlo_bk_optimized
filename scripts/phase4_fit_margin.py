"""Experimental cheap feasible network fitting, then bounded C2/BK checks.

Original initial guards, reduced QP, scalar profiling and real BK are reused.
No historical coupling-mismatched BK gradient is used in this experiment.
"""

import argparse
import copy
import json
import math
import shutil
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import phase4_network_finetuning as old
import torch
from phase4_alternating_scalars import FixedScalarLoss
from phase4_c2_frozen import OUTPUT as SOURCE
from phase4_c2_frozen import CheapFeasibility, local_interval
from phase4_c2_priority import snapshot
from phase4_joint_scalars import PhysicalLogModel, profile_sigma, scalar_values

from nlo_torch.spectral_refiner import DifferentiableBKSpectralLoss

OUTPUT = SOURCE.parent / "phase4_fit_margin"


def load_problem(source):
    problem, bk, _, meta = old.setup()
    saved = torch.load(source / "final.pt", map_location="cpu", weights_only=False)
    problem.model.load_state_dict(saved["model_state"], strict=True)
    problem.model = PhysicalLogModel(problem.model)
    problem.model.load_state_dict(saved["joint_state"], strict=True)
    problem.model.log_c2.requires_grad_(False)
    problem.model.log_sigma0.requires_grad_(False)
    assert sum(p.numel() for p in problem.net.parameters()) == 15914
    assert scalar_values(problem)["C2"] == 0.7508880209083632
    assert torch.equal(problem.model(problem.r).detach().cpu(), saved["N0"])
    optimizer = torch.optim.SGD(problem.net.parameters(), lr=1.0, momentum=0.9)
    optimizer.load_state_dict(saved["optimizer_state"])
    return problem, bk, saved, optimizer, meta


def constraint_vector(problem):
    values = problem.protected_residuals(3)
    parts, names = [problem.optimization_domain_constraints().flatten()], []
    names += ["input_domain"] * parts[0].numel()
    for name, value in values.items():
        parts.append(value.flatten())
        names += [name] * value.numel()
    return torch.cat(parts), names


def linearization(problem, active_margin=0.1, extra=()):
    parameters = list(problem.net.parameters())
    values, names = constraint_vector(problem)
    active = torch.nonzero(values.detach() > -active_margin).flatten().tolist()
    active = sorted(set(active).union(extra))
    rows = []
    for index in active:
        gs = torch.autograd.grad(values[index], parameters, retain_graph=True, allow_unused=True)
        rows.append(
            old.flatten(
                [
                    torch.zeros_like(p) if g is None else g
                    for p, g in zip(parameters, gs, strict=True)
                ]
            ).detach()
        )
    return values.detach(), names, active, torch.stack(rows)


def old_direction_diagnostic(problem, source, root):
    values, names, active, matrix = linearization(problem)
    prior = json.loads((source / "cheap_network_probe/result.json").read_text())
    z = np.load(source / "cheap_network_probe/direction.npz")
    delta = torch.as_tensor(z["parameter_delta"], device=problem.r.device)
    predicted = values[active] + matrix @ delta
    worst = int(predicted.argmax())
    record = dict(
        reused_previous_actual_audit=True,
        new_network_candidate_checks=0,
        direction_norm=float(delta.norm()),
        active_rows=len(active),
        maximum_predicted_residual=float(predicted.max()),
        predicted_worst_global_index=active[worst],
        predicted_worst_family=names[active[worst]],
        parent_curvature_maximum=float(
            values[[i for i, n in enumerate(names) if n.startswith("log_curvature")]].max()
        ),
        recorded_actual_curvature_maximum=prior["initial"]["residual_max"][
            "log_curvature_nonpositive_Y0"
        ],
        source_BK_gradients_used=False,
    )
    np.savez_compressed(
        root / "old_direction_linearization.npz",
        indices=active,
        parent=values[active].cpu(),
        predicted=predicted.cpu(),
        normal_norm=matrix.norm(dim=1).cpu(),
    )
    old.write(root / "old_direction_diagnostic.json", record)
    print("OLD_DIRECTION", record, flush=True)
    return record


class Metric:
    """SPD parameter metric; optional full physical-amplitude Jacobian + ridge."""

    def __init__(self, problem, kind, root):
        self.kind, self.v, self.factor = kind, None, None
        self.lam = 1.0
        if kind == "network":
            return
        start = time.perf_counter()
        parameters = list(problem.net.parameters())
        n = problem.model(problem.r)
        rows = []
        for value in n:
            gradients = torch.autograd.grad(value, parameters, retain_graph=True)
            rows.append(old.flatten(gradients).detach())
        j = torch.stack(rows)
        del rows, n
        _, singular, self.v = torch.linalg.svd(j, full_matrices=False)
        self.lam = float(singular[0].square()) * 1e-6
        self.factor = ((singular.square() + self.lam) / self.lam).rsqrt() - 1
        self.j = j
        old.write(
            root / "amplitude_metric.json",
            dict(
                definition="H = J.T @ J + lambda I; full 15914-dimensional SPD metric",
                regularization=self.lam,
                relative_regularization=1e-6,
                condition_number=float((singular[0].square() + self.lam) / self.lam),
                Jacobian_shape=list(j.shape),
                fixed_boundary_rows=int((j.norm(dim=1) == 0).sum()),
                regularization_scope="Optimization metric only; objective and guards unchanged",
                seconds=time.perf_counter() - start,
            ),
        )
        np.savez_compressed(root / "amplitude_jacobian.npz", J=j.cpu(), singular=singular.cpu())

    def inverse_root(self, x):
        if self.v is None:
            return x
        return (x + ((x @ self.v.T) * self.factor) @ self.v) / math.sqrt(self.lam)


class CheapSearch:
    def __init__(self, problem, source, optimizer, root):
        from src.feasible import vector

        self.problem, self.source, self.optimizer, self.root = problem, source, optimizer, root
        self.parameters = list(problem.net.parameters())
        self.origin = vector(self.parameters).clone()
        self.original_n = problem.model(problem.r).detach().clone()
        self.original_loss = float(problem.data()[1].detach())
        self.best = self.origin.clone()
        self.best_loss = self.original_loss
        self.records = []
        self.solves = []
        self.accepted = []

    def evaluate(self, theta, label, predicted=None):
        from src.feasible import assign

        if len(self.records) >= 30:
            raise RuntimeError("30 cheap network candidate checks exhausted")
        started = time.perf_counter()
        assign(self.parameters, theta)
        sigma = profile_sigma(self.problem, *map(float, self.problem.model.log_bounds[1]))
        audit = old.initial_audit(self.problem)
        with torch.no_grad():
            values, names = constraint_vector(self.problem)
            n = self.problem.model(self.problem.r)
        reasons = [name for name, value in audit["residual_max"].items() if value > 0]
        if not audit["structure"]["passed"]:
            reasons.append("structure")
        if not audit["input_domain"]["passed"]:
            reasons.append("input_domain")
        if not audit["chi2_cap_pass"]:
            reasons.append("original_loss_cap")
        feasible = audit["passed"] and audit["chi2_cap_pass"]
        improved = feasible and audit["original_loss"] < self.best_loss - 1e-7
        index = len(self.records) + 1
        path = self.root / "cheap_candidates" / f"candidate_{index:02d}"
        path.mkdir(parents=True, exist_ok=True)
        record = dict(
            index=index,
            label=label,
            provisional=True,
            actual_initial_audit=audit,
            sigma_profile=sigma,
            reasons=reasons,
            feasible=feasible,
            improved_best_data=improved,
            parameter_norm_from_source=float((theta - self.origin).norm()),
            amplitude_norm_from_source=float((n - self.original_n).norm()),
            amplitude_Linf_from_source=float((n - self.original_n).abs().max()),
            original_loss_reduction=self.original_loss - audit["original_loss"],
            curvature_maximum=audit["residual_max"]["log_curvature_nonpositive_Y0"],
            predicted=predicted,
            BK_validated=False,
            seconds=time.perf_counter() - started,
        )
        self.records.append(record)
        torch.save(
            dict(
                joint_state=copy.deepcopy(self.problem.model.state_dict()),
                optimizer_state=copy.deepcopy(self.optimizer.state_dict()),
                N0=n.cpu(),
                initial=audit,
                record=record,
            ),
            path / "provisional.pt",
        )
        np.savez_compressed(path / "residuals.npz", value=values.cpu(), family=np.asarray(names))
        old.write(path / "audit.json", record)
        if improved:
            self.best, self.best_loss = theta.clone(), audit["original_loss"]
            self.accepted.append(str(path))
        old.write(self.root / "cheap_candidates.json", self.records)
        print(
            "CHEAP_CANDIDATE",
            index,
            label,
            "loss",
            audit["original_loss"],
            "curvature",
            record["curvature_maximum"],
            "feasible",
            feasible,
            flush=True,
        )
        return record, values

    def attempt(
        self,
        metric,
        radius,
        safety,
        *,
        max_corrections=2,
        direction_gradient=None,
        direction_objective="original_data_loss",
    ):
        """Successive nonlinear relinearization; no retry along the same ray."""
        from src.feasible import assign
        from src.halfspace_projection import reduced_qp_projection

        base = self.best.clone()
        assign(self.parameters, base)
        if direction_gradient is None:
            _, loss, _, _ = self.problem.data()
            gradient = old.flatten(torch.autograd.grad(loss, self.parameters)).detach()
        else:
            gradient = direction_gradient.detach().clone()
            if gradient.shape != base.shape or not bool(torch.isfinite(gradient).all()):
                raise ValueError("Invalid cheap direction gradient")
        raw = -metric.inverse_root(metric.inverse_root(gradient))
        proposal = raw * (radius / raw.norm())
        expansion, extra = base.clone(), []
        for correction in range(max_corrections + 1):
            if len(self.records) >= 30:
                break
            started = time.perf_counter()
            assign(self.parameters, expansion)
            values, names, active, a = linearization(self.problem, extra=extra)
            offset = expansion - base
            target = values.new_tensor(
                [-safety if names[i].startswith("log_curvature") else 0.0 for i in active]
            )
            b = target - values[active] + a @ offset
            wa = metric.inverse_root(a)
            lengths = wa.norm(dim=1)
            good = lengths > 1e-20
            wa, b = wa[good] / lengths[good, None], b[good] / lengths[good]
            # H**(1/2) proposal, using the inverse of the inverse-root action.
            target_white = (
                proposal
                if metric.v is None
                else (
                    proposal
                    + ((proposal @ metric.v.T) * (-metric.factor / (1 + metric.factor))) @ metric.v
                )
                * math.sqrt(metric.lam)
            )
            try:
                z = reduced_qp_projection(wa, b, target_white, 0.0)
                direction = metric.inverse_root(z)
            except RuntimeError as exc:
                self.solves.append(
                    dict(
                        metric=metric.kind,
                        radius=radius,
                        safety=safety,
                        correction=correction,
                        error=str(exc),
                        seconds=time.perf_counter() - started,
                    )
                )
                old.write(self.root / "qp_solves.json", self.solves)
                break
            # This is an optimization step cap, not an altered initial condition.
            direction *= min(1.0, radius / max(float(direction.norm()), 1e-300))
            predicted = values[active] + a @ (direction - offset)
            diag = dict(
                metric=metric.kind,
                radius=radius,
                safety=safety,
                correction=correction,
                active_rows=len(active),
                direction_objective=direction_objective,
                predicted_objective_decrease=-float(gradient @ direction),
                predicted_data_decrease=(
                    -float(gradient @ direction)
                    if direction_objective == "original_data_loss"
                    else None
                ),
                predicted_constraint_maximum=float(predicted.max()),
                predicted_curvature_maximum=max(
                    float(predicted[j])
                    for j, i in enumerate(active)
                    if names[i].startswith("log_curvature")
                ),
                linearization_parameter_offset=float(offset.norm()),
                direction_norm=float(direction.norm()),
                seconds=time.perf_counter() - started,
            )
            self.solves.append(diag)
            old.write(self.root / "qp_solves.json", self.solves)
            record, actual = self.evaluate(
                base + direction, f"{metric.kind}_r{radius:g}_s{safety:g}_sqp{correction}", diag
            )
            if record["improved_best_data"]:
                break
            if record["feasible"]:
                break
            extra = torch.nonzero(actual > -safety).flatten().tolist()
            expansion = base + direction
        assign(self.parameters, self.best)


def run_search(problem, source, optimizer, root):
    from src.feasible import assign

    search = CheapSearch(problem, source, optimizer, root)
    old_delta = torch.as_tensor(
        np.load(SOURCE / "cheap_network_probe/direction.npz")["parameter_delta"],
        device=problem.r.device,
    )
    search.evaluate(search.origin + old_delta, "old_direction_recheck")
    assign(search.parameters, search.origin)
    metric = Metric(problem, "network", root)
    for radius, safety in ((3.125e-5, 0.005), (6.25e-5, 0.01), (1.25e-4, 0.02)):
        search.attempt(metric, radius, safety)
    metric = Metric(problem, "amplitude", root)
    for radius, safety in ((6.25e-5, 0.005), (1.25e-4, 0.01), (2.5e-4, 0.02)):
        search.attempt(metric, radius, safety)
    # Continue only with newly linearized, feasible initial states, not ray shrinking.
    for radius in (1.25e-4, 2.5e-4, 5e-4):
        if len(search.records) >= 27:
            break
        search.attempt(metric, radius, 0.01)
    assign(search.parameters, search.best)
    old.write(
        root / "cheap_summary.json",
        dict(
            candidate_checks=len(search.records),
            provisional_data_updates=len(search.accepted),
            provisional_paths=search.accepted,
            original_loss=search.original_loss,
            best_loss=search.best_loss,
            source_BK_gradients_used=False,
            BK_forward_count=0,
            BK_backward_count=0,
        ),
    )
    return search


def cheap(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    existing = (root / "input_provenance.json").exists()
    if (root / "cheap_candidates.json").exists():
        raise FileExistsError("Preserve existing search; use its saved provisional state")
    start = time.perf_counter()
    problem, bk, source, optimizer, meta = load_problem(args.source)
    audit = old.initial_audit(problem)
    assert audit["passed"] and audit["chi2_cap_pass"]
    meta = dict(
        original_phase3_setup=meta,
        source=str(args.source / "final.pt"),
        source_sha256=old.sha(args.source / "final.pt"),
        source_commit="5c9ddb0",
        source_iteration=21,
        C2=scalar_values(problem)["C2"],
        sigma0=scalar_values(problem)["sigma0"],
        training_network_parameters=15914,
        target_rapidities=[2, 4, 6, 8, 10],
        samples=100000,
        seed=7,
        backward_mode="stage_cache",
        fixed=["network architecture", "physical ranges", "formal thresholds"],
        blocks=["cheap network at fixed C2", "forward-only C2; bounded sigma0"],
        historical_BK_gradient_used=False,
        max_cheap_network_checks=30,
        max_true_candidate_forwards=3,
        initial=scalar_values(problem),
    )
    if not existing:
        old.write(root / "input_provenance.json", meta)
        old.write(root / "initial_audit.json", audit)
        torch.save(source, root / "source_iteration21.pt")
        old_direction_diagnostic(problem, args.source, root)
    search = run_search(problem, source, optimizer, root)
    old.write(root / "cheap_timing.json", dict(seconds=time.perf_counter() - start))
    return search


def coupled(args):
    import phase4_y0_ordering as ordering

    root = args.output
    if (root / "coupled_candidates.json").exists():
        raise FileExistsError("Preserve existing BK trials")
    start = time.perf_counter()
    problem, bk, source, optimizer, _ = load_problem(args.source)
    base_status = json.loads((args.source / "status.json").read_text())
    before = base_status["final_low_objectives"]
    before_high = base_status["final_high_budget"]["after"]
    layer = FixedScalarLoss(
        bk,
        dict(active_pairs=source["active_pairs"], weights=source["ordering_weights"]),
        problem.model,
    )
    base_logc = float(problem.model.log_c2)
    profiles = []
    # Meaningful and distinct safe states: best profiled fit, network-only SQP,
    # and the first smaller successful nonlinear correction.
    for index in (13, 7, 6):
        path = root / "cheap_candidates" / f"candidate_{index:02d}"
        saved = torch.load(path / "provisional.pt", map_location="cpu", weights_only=False)
        assert saved["record"]["feasible"] and saved["record"]["improved_best_data"]
        problem.model.load_state_dict(saved["joint_state"], strict=True)
        initial = old.initial_audit(problem)
        assert initial["passed"] and initial["chi2_cap_pass"]
        profile_path = root / "profiles" / f"candidate_{index:02d}"
        profile_path.mkdir(parents=True, exist_ok=True)
        cheap_model = CheapFeasibility(problem, profile_path, initial)
        interval = local_interval(cheap_model, base_logc, cheap_model.bounds)
        target = interval["upper"]["safe_log_c2"]
        rec = cheap_model(target)
        current_audit = old.initial_audit(problem)
        assert current_audit["passed"] and current_audit["chi2_cap_pass"]
        row = dict(
            cheap_index=index,
            path=str(path),
            interval=interval,
            target_log_c2=target,
            target_log_sigma0=rec["log_sigma0"],
            **scalar_values(problem),
            original_loss_at_fixed_C2=initial["original_loss"],
            original_loss_at_new_upper=rec["initial"]["original_loss"],
            actual_upper_increase=interval["upper"]["safe_C2"] - source["C2"],
            parameter_norm=saved["record"]["parameter_norm_from_source"],
            amplitude_norm=saved["record"]["amplitude_norm_from_source"],
            initial=current_audit,
            profiling_evaluations=len(cheap_model.records),
            profiling_seconds=sum(r["seconds"] for r in cheap_model.records),
        )
        profiles.append(row)
        old.write(root / "profiles.json", profiles)
        old.write(profile_path / "interval.json", interval)
        print(
            "PROFILE",
            index,
            "upper_C2",
            row["C2"],
            "fixed_C2_loss",
            initial["original_loss"],
            flush=True,
        )
    profiles.sort(key=lambda r: r["C2"], reverse=True)
    candidates, selected = [], None
    for row in profiles:
        if row["actual_upper_increase"] < 1e-5:
            continue
        state = torch.load(
            Path(row["path"]) / "provisional.pt", map_location="cpu", weights_only=False
        )
        problem.model.load_state_dict(state["joint_state"], strict=True)
        with torch.no_grad():
            problem.model.log_c2.copy_(problem.r.new_tensor(row["target_log_c2"]))
            problem.model.log_sigma0.copy_(problem.r.new_tensor(row["target_log_sigma0"]))
        problem.model.requires_grad_(False)
        audit = old.initial_audit(problem)
        assert audit["passed"] and audit["chi2_cap_pass"]
        path = root / "coupled_candidates" / f"candidate_{len(candidates) + 1:02d}"
        t = time.perf_counter()
        with torch.no_grad():
            n = problem.model(problem.r)
            out = layer(n)
            after = ordering.save_state(path, problem, out, n, audit, layer)
        reasons, actual = ordering.rejection(
            before,
            after,
            audit,
            base_status["original_loss"],
            audit["original_loss"],
            source["weight"],
            layer,
        )
        record = dict(
            index=len(candidates) + 1,
            cheap_index=row["cheap_index"],
            **scalar_values(problem),
            initial=audit,
            before=before,
            after=after,
            reasons=reasons,
            provisional=not reasons,
            actual_weighted_improvement=actual,
            coupling_binding=layer.bk._api.last_coupling_binding,
            timing=out.timing,
            seconds=time.perf_counter() - t,
            path=str(path),
            current_BK_gradient_computed=False,
        )
        candidates.append(record)
        old.write(path / "decision.json", record)
        old.write(root / "coupled_candidates.json", candidates)
        print(
            "COUPLED",
            record["index"],
            "C2",
            record["C2"],
            "joint_loss",
            after["joint_spectral_loss"],
            "reasons",
            reasons,
            flush=True,
        )
        if not reasons:
            selected = record
            break  # A demonstrated new feasible branch is sufficient; avoid extra BK trials.
    high = dict(executed=False, passed=False)
    if selected is not None:
        audit = selected["initial"]
        high_bk = DifferentiableBKSpectralLoss(
            problem.r,
            bk.k,
            replace(bk.bk_config, MCINTPOINTS=500000),
            plan=bk.plan,
            seed=7,
            profile=True,
            backward_mode="stage_cache",
        )
        high_layer = FixedScalarLoss(
            high_bk, dict(active_pairs=layer.active, weights=layer.weights), problem.model
        )
        t = time.perf_counter()
        with torch.no_grad():
            n = problem.model(problem.r)
            out = high_layer(n)
            after = ordering.save_state(root / "final_500000", problem, out, n, audit, high_layer)
        reasons, actual = ordering.rejection(
            before_high,
            after,
            audit,
            base_status["original_loss"],
            audit["original_loss"],
            source["weight"],
            layer,
        )
        high = dict(
            executed=True,
            passed=not reasons,
            reasons=reasons,
            before=before_high,
            after=after,
            actual_weighted_improvement=actual,
            seconds=time.perf_counter() - t,
        )
        old.write(root / "high_budget_validation.json", high)
        final = snapshot(
            problem,
            optimizer,
            source,
            layer,
            source["weight"],
            source["step_norm"],
            22,
            args.source / "final.pt",
        )
        final.update(
            current_BK_gradient_computed=False,
            source_BK_gradients_used=False,
            gradient_reference=None,
            gradients=None,
            original_initial_audit=audit,
            final_500000=high,
            selected_candidate=selected,
            sampling=dict(MC=100000, final_MC=500000, seed=7, maxy=10),
            optimizer_note=(
                "Restored source SGD state retained; sequential QP directions, no SGD step"
            ),
            original_loss=audit["original_loss"],
            formal_initial_pass=audit["passed"],
            accepted=high["passed"],
        )
        torch.save(
            final, root / ("final.pt" if high["passed"] else "failed_high_budget_candidate.pt")
        )
    status = dict(
        status="complete_experimental",
        accepted=high["passed"],
        source=str(args.source / "final.pt"),
        source_iteration=21,
        final_iteration=22 if high["passed"] else 21,
        selected=selected,
        high_budget=high,
        real_candidate_forwards=len(candidates),
        high_budget_forwards=int(high["executed"]),
        BK_backwards=0,
        current_BK_gradient_computed=False,
        source_BK_gradients_used=False,
        coupled_phase_seconds=time.perf_counter() - start,
        cheap_phase_seconds=json.loads((root / "cheap_timing.json").read_text())["seconds"],
        acceptance_gate="unpassed_unchanged",
    )
    old.write(root / "status.json", status)
    shutil.copy2(__file__, root / "executed_driver.py")
    print("COMPLETE", status["accepted"], "candidate_forwards", len(candidates), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--phase", choices=("cheap", "coupled"), default="cheap")
    args = parser.parse_args()
    if args.phase == "cheap":
        cheap(args)
    else:
        coupled(args)
