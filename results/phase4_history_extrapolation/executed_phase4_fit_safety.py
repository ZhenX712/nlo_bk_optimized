"""Search-only fit reserve and existing cheap-data restoration for Phase4.

No BK, spectral objective, physical threshold, or initial-state constraint is
defined here. All actual candidates use the current continuation audit.
"""

import copy
import json
import time

import phase4_network_finetuning as old
import torch
from phase4_joint_scalars import profile_sigma


def qp_direction(problem, gradient, radius, margin):
    from continue_phase2_spectral_training import fit_residuals
    from src.feasible import project_direction

    parameters = list(problem.net.parameters())
    if not bool(torch.isfinite(gradient).all()) or float(gradient.norm()) == 0:
        raise ValueError("Search needs a finite nonzero gradient")

    def constraints():
        hard = problem.protected_residuals(2)
        strict = problem.protected_residuals(3)["strict_decrease_Y0"]
        parts = [
            problem.optimization_domain_constraints(),
            strict.topk(32).values,
            fit_residuals(problem, total_margin=margin),
        ]
        parts += [v.flatten().topk(min(32, v.numel())).values for v in hard.values()]
        return torch.cat(parts)

    proposal = -gradient / gradient.norm() * radius
    direction, active = project_direction(
        parameters,
        proposal,
        constraints,
        active_margin=0.1,
        inward_bias=0.02,
        solver="reduced_qp",
    )
    direction *= min(1.0, radius / max(float(direction.norm()), 1e-300))
    return direction, active


def normal_candidates(problem, gradient, original_gradient, parent, radius, margins, root):
    """Solve once per reserve, then fraction the SAME direction after cheap audits."""
    from continue_phase2_spectral_training import cheap_reasons, initial_audit
    from src.feasible import assign, vector

    root.mkdir(parents=True, exist_ok=True)
    parameters = list(problem.net.parameters())
    origin = vector(parameters).clone()
    records, feasible = [], []
    start = time.perf_counter()
    for margin in margins:
        problem.model.load_state_dict(parent)
        direction, active = qp_direction(problem, gradient, radius, margin)
        # Both requested reserves are tested at full length before any BK flow.
        for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
            problem.model.load_state_dict(parent)
            delta = fraction * direction
            assign(parameters, origin + delta)
            sigma = profile_sigma(problem, *map(float, problem.model.log_bounds[1]))
            audit = initial_audit(problem)
            reasons = cheap_reasons(audit)
            predicted = -float(gradient @ delta)
            if predicted <= 1e-8:
                reasons.append("no_meaningful_predicted_BK_descent")
            record = dict(
                index=len(records) + 1,
                kind="spectral_QP",
                fit_safety_margin=margin,
                formal_total_cap=2.2999,
                QP_total_cap=2.2999 - margin,
                fraction_to_boundary=fraction,
                trust_radius=radius * fraction,
                actual_parameter_norm=float(delta.norm()),
                predicted_decrease=predicted,
                predicted_original_decrease=-float(original_gradient @ delta),
                active_rows=active,
                initial=audit,
                sigma_profile=sigma,
                status="rejected_cheap" if reasons else "provisional_cheap_pass",
                reasons=reasons,
                BK_forward=False,
            )
            records.append(record)
            if not reasons:
                feasible.append(
                    dict(
                        state=copy.deepcopy(problem.model.state_dict()),
                        record=record,
                        direction=delta.detach().clone(),
                    )
                )
    problem.model.load_state_dict(parent)
    old.write(
        root / "cheap_probes.json",
        dict(
            records=records,
            seconds=time.perf_counter() - start,
            reused_one_gradient=True,
            new_BK_forward=0,
            new_BK_backward=0,
        ),
    )
    # At most one candidate per fraction: near-identical margins need no extra flow.
    selected = {}
    for spec in feasible:
        f = spec["record"]["fraction_to_boundary"]
        if (
            f not in selected
            or spec["record"]["predicted_decrease"] > selected[f]["record"]["predicted_decrease"]
        ):
            selected[f] = spec
    return sorted(selected.values(), key=lambda s: -s["record"]["predicted_decrease"])


def restoration_candidates(
    problem, original_gradient, parent, radius, root, margin, *, spectral_gradient=None
):
    """Reuse cheap network-metric fit descent, sigma profiling, and bounded C2 trials.

    Intermediate states are provisional. Neither a cheap fit improvement nor
    a C2 change is accepted without the caller's full real-BK protections.
    """
    from continue_phase2_spectral_training import cheap_reasons, initial_audit
    from phase4_alternating_scalars import set_scalars
    from phase4_fit_margin import Metric
    from src.feasible import assign, vector

    root.mkdir(parents=True, exist_ok=True)
    problem.model.load_state_dict(parent)
    parameters = list(problem.net.parameters())
    origin = vector(parameters).clone()
    base_loss = float(problem.data()[1].detach())
    base_c, base_s = float(problem.model.log_c2), float(problem.model.log_sigma0)
    metric = Metric(problem, "network", root)
    gradient = metric.inverse_root(metric.inverse_root(original_gradient))
    records = []
    recovered = None
    for gain in (0.005, 0.01, 0.0025):
        problem.model.load_state_dict(parent)
        # Same full-network metric and cheap projected-data descent as prior runs.
        recovery_radius = min(0.008, 1.1 * gain / max(float(gradient.norm()), 1e-300))
        direction, active = qp_direction(problem, gradient, recovery_radius, margin)
        for fraction in (1.0, 0.5, 0.25, 0.125):
            problem.model.load_state_dict(parent)
            assign(parameters, origin + fraction * direction)
            profile = profile_sigma(problem, *map(float, problem.model.log_bounds[1]))
            audit = initial_audit(problem)
            reasons = cheap_reasons(audit)
            reduction = base_loss - audit["original_loss"]
            record = dict(
                kind="cheap_fit_restoration",
                target_fit_recovery=gain,
                actual_fit_recovery=reduction,
                initial=audit,
                sigma_profile=profile,
                fraction=fraction,
                active_rows=active,
                reasons=reasons,
                provisional=True,
                BK_forward=False,
                BK_backward=False,
            )
            records.append(record)
            if not reasons and reduction >= min(0.005, gain * 0.5):
                recovered = dict(
                    state=copy.deepcopy(problem.model.state_dict()),
                    audit=audit,
                    direction=(vector(parameters) - origin).clone(),
                    radius=recovery_radius,
                    active_rows=active,
                )
                break
        if recovered is not None:
            break
    specs = []
    if recovered is not None:
        problem.model.load_state_dict(recovered["state"])
        torch.save(
            dict(
                joint_state=recovered["state"],
                initial=recovered["audit"],
                provisional=True,
                BK_validated=False,
            ),
            root / "provisional_network.pt",
        )
        # Symmetric local scalar search: no sign of the BK response is assumed.
        deltas = [-0.003, 0.003, 0.0, -0.001, 0.001]
        history_path = root.parent.parent / "history.json"
        if history_path.exists():
            past = json.loads(history_path.read_text())
            known = [r for r in past if r.get("kind") == "joint_fit_restoration"]
            if known:
                sign = 1 if known[-1]["delta_log_c2"] > 0 else -1
                deltas = [sign * 0.003, -sign * 0.003, 0.0, sign * 0.001, -sign * 0.001]
        for delta_log_c2 in deltas:
            set_scalars(problem, base_c + delta_log_c2, base_s)
            bounds_pass = bool((problem.model.scalar_constraints() <= 0).all())
            if not bounds_pass:
                records.append(
                    dict(
                        kind="scalar_probe",
                        delta_log_c2=delta_log_c2,
                        reasons=["physical_scalar_bounds"],
                        BK_forward=False,
                    )
                )
                continue
            profile = profile_sigma(problem, *map(float, problem.model.log_bounds[1]))
            audit = initial_audit(problem)
            reasons = cheap_reasons(audit)
            record = dict(
                kind="joint_fit_restoration",
                fit_safety_margin=margin,
                delta_log_c2=delta_log_c2,
                C2=float(problem.model.c2()),
                sigma0=float(problem.model.sigma0()),
                initial=audit,
                sigma_profile=profile,
                trust_radius=recovered["radius"],
                actual_parameter_norm=float(recovered["direction"].norm()),
                active_rows=recovered["active_rows"],
                fraction_to_boundary=1.0,
                predicted_decrease=None,
                predicted_original_decrease=base_loss - audit["original_loss"],
                prediction_scope="No BK prediction at changed C2 or provisional network",
                reasons=reasons,
                provisional=True,
                BK_forward=False,
            )
            if delta_log_c2 == 0.0 and spectral_gradient is not None:
                predicted = -float(spectral_gradient @ recovered["direction"])
                record["network_only_predicted_BK_decrease"] = predicted
                if predicted <= 1e-8:
                    reasons.append("cached_gradient_predicts_network_only_BK_ascent")
            records.append(record)
            if not reasons:
                specs.append(
                    dict(
                        state=copy.deepcopy(problem.model.state_dict()),
                        record=record,
                        direction=recovered["direction"],
                    )
                )
    problem.model.load_state_dict(parent)
    old.write(
        root / "cheap_recovery.json",
        dict(
            records=records,
            recovered=recovered is not None,
            source_fit_loss=base_loss,
            provisional_only=True,
            new_BK_forward=0,
            new_BK_backward=0,
        ),
    )
    return specs


def candidates(
    problem,
    gradient,
    original_gradient,
    parent,
    radius,
    margins,
    root,
    *,
    recover_first=False,
    recovery_enabled=False,
    tiny_threshold=0.001,
):
    """Keep gradient fixed until one true candidate is accepted or all rays fail."""
    normal = normal_candidates(
        problem, gradient, original_gradient, parent, radius, margins, root / "fit_margin_probes"
    )
    recovered = False
    predicted_tiny = bool(normal) and normal[0]["record"]["predicted_decrease"] < tiny_threshold
    if (recover_first or predicted_tiny) and recovery_enabled:
        recovered = True
        yield from restoration_candidates(
            problem,
            original_gradient,
            parent,
            radius,
            root / "fit_recovery",
            max(margins),
            spectral_gradient=gradient,
        )
    yield from normal
    if not recovered and recovery_enabled:
        yield from restoration_candidates(
            problem,
            original_gradient,
            parent,
            radius,
            root / "fit_recovery",
            max(margins),
            spectral_gradient=gradient,
        )
