"""Experimental Phase4 continuation in (15914 network weights, log C2, log sigma0).

The original model, data objective and reduced QP are reused. Only the scalar
optimization chart changes; physical bounds and all original guards are kept.
One combined real BK reverse per gradient point, with accepted graphs reused.
"""

import argparse
import copy
import fcntl
import gc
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
from zero_adjoint_diagnostics import reverse_counts

from nlo_torch.bk.differentiable import DifferentiableBKResult
from nlo_torch.spectral_refiner import BKSpectralLossResult, DifferentiableBKSpectralLoss
from nlo_torch.spectral_refiner.api import rapidity_indices
from nlo_torch.spectral_refiner.objectives import focused, residuals

SOURCE = ordering.OUTPUT
OUTPUT = SOURCE.parent / "phase4_joint_scalars"


class PhysicalLogModel(torch.nn.Module):
    """Same network and scalar functions, in nonsaturating physical-log coordinates."""

    def __init__(self, model):
        super().__init__()
        self.amplitude_network = model.amplitude_network
        self.register_buffer("c2_range", model.c2_range.clone())
        self.register_buffer("sigma0_range", model.sigma0_range.clone())
        self.log_c2 = torch.nn.Parameter(model.c2().detach().log())
        self.log_sigma0 = torch.nn.Parameter(model.sigma0().detach().log())
        self.register_buffer(
            "log_bounds",
            self.c2_range.new_tensor(
                [
                    self.interior_log_bounds(self.c2_range),
                    self.interior_log_bounds(self.sigma0_range),
                ]
            ),
        )

    @staticmethod
    def interior_log_bounds(bounds):
        lo, hi = map(float, bounds)
        a, b = math.log(lo), math.log(hi)
        while math.exp(a) <= lo:
            a = math.nextafter(a, math.inf)
        while math.exp(b) >= hi:
            b = math.nextafter(b, -math.inf)
        return a, b

    def c2(self):
        return self.log_c2.exp()

    def sigma0(self):
        return self.log_sigma0.exp()

    def forward(self, r):
        return self.amplitude_network(r)

    def scalar_constraints(self):
        v = torch.stack((self.log_c2, self.log_sigma0))
        return torch.cat((self.log_bounds[:, 0] - v, v - self.log_bounds[:, 1]))

    def legacy_state(self):
        state = {
            "amplitude_network." + k: v.detach().cpu().clone()
            for k, v in self.amplitude_network.state_dict().items()
        }
        for name, value, bounds in (
            ("c2", self.c2(), self.c2_range),
            ("sigma0", self.sigma0(), self.sigma0_range),
        ):
            state[name + "_range"] = bounds.detach().cpu().clone()
            state["raw_" + name] = ((value - bounds[0]) / (bounds[1] - value)).log().detach().cpu()
        return state


class JointLoss(ordering.AnchoredLoss):
    def forward(self, n, *, log_c2=None, replay=None):
        self.forward_calls += 1
        base = self.bk(n, log_c2=log_c2, replay=replay)
        started = time.perf_counter()
        s0 = ordering.initial_filon(self.bk, n)
        out = self.compose(base, torch.cat((s0[None], base.spectra), 0))
        old.sync()
        out.timing = dict(base.timing, Y0_and_ordering_s=time.perf_counter() - started)
        return out


def params_for(problem):
    return [*problem.net.parameters(), problem.model.log_c2, problem.model.log_sigma0]


def scalar_values(problem):
    return dict(
        C2=float(problem.model.c2().detach()), sigma0=float(problem.model.sigma0().detach())
    )


def full_cotangent(out, layer):
    # Rebuild only the scalar objective, not BK/Filon; freeze its actual cotangent
    # for a representative fixed-replay coupling derivative diagnostic.
    s = out.full_spectra.detach().requires_grad_()
    p, m = residuals(s[1:], layer.bk.k)
    p, m = (torch.stack([focused(row) for row in v]) for v in (p, m))
    value = (p.sum() + p.max()) + (m.sum() + m.max())
    value = value + sum(
        layer.weights[ordering.key(pair)] * layer.orders[ordering.key(pair)](s, layer.y).loss
        for pair in layer.active
    )
    torch.testing.assert_close(value, out.total_loss.detach(), rtol=0, atol=0)
    return torch.autograd.grad(value, s)[0].detach()


def backward(problem, layer, path, weight, prepared=None):
    path.mkdir(parents=True, exist_ok=True)
    params = params_for(problem)
    problem.model.zero_grad(set_to_none=True)
    old.sync()
    started = time.perf_counter()
    _, original, _, _ = problem.data()
    go = old.flatten(torch.autograd.grad(original, params, retain_graph=True)).detach()
    if prepared is None:
        n = problem.model(problem.r)
        out = layer(n, log_c2=problem.model.log_c2)
    else:
        out, n = prepared
    n.retain_grad()
    cotangent = full_cotangent(out, layer)
    # A disconnected scalar is queried without traversing the RK graph.
    sigma_direct = torch.autograd.grad(
        out.total_loss, problem.model.log_sigma0, allow_unused=True, retain_graph=True
    )[0]
    assert sigma_direct is None
    old.sync()
    forward_done = time.perf_counter()
    with reverse_counts(True) as counts:
        (original + weight * out.total_loss).backward()
    old.sync()
    end = time.perf_counter()
    combined = old.flatten([p.grad for p in params]).detach()
    gs = (combined - go) / weight
    if not bool(torch.isfinite(gs).all() & torch.isfinite(go).all()):
        raise FloatingPointError("Nonfinite joint gradient; no gradient clipping or repair")
    assert gs[-1] == 0 and gs[:-2].norm() > 0 and gs[-2].abs() > 0
    timing = dict(
        out.timing,
        original_and_forward_s=forward_done - started,
        combined_backward_s=end - forward_done,
        total_s=end - started,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        reverse_counts=dict(counts),
    )
    record = dict(
        **scalar_values(problem),
        original_loss=float(original.detach()),
        weight=weight,
        BK_theta_norm=float(gs[:-2].norm()),
        BK_log_c2=float(gs[-2]),
        original_theta_norm=float(go[:-2].norm()),
        original_log_c2=float(go[-2]),
        original_log_sigma0=float(go[-1]),
        BK_log_sigma0="disconnected",
        timing=timing,
        coupling_binding=layer.bk._api.last_coupling_binding,
    )
    np.savez_compressed(
        path / "gradient.npz",
        original=go.cpu(),
        spectral=gs.cpu(),
        combined=combined.cpu(),
        N0_spectral=(n.grad / weight).cpu(),
        full_spectral_cotangent=cotangent.cpu(),
        parameter_names=np.asarray(
            [name for name, _ in problem.net.named_parameters()] + ["log_c2", "log_sigma0"]
        ),
    )
    old.write(path / "backward.json", record)
    print("BACKWARD", old.jsonable(record), flush=True)
    return out, n, go, gs, cotangent, timing


def profile_sigma(problem, lower, upper):
    """Cheap bounded original correlated objective; sigma0 never enters BK."""
    from scipy.optimize import minimize_scalar
    from src.objective import chi2_groups

    t = time.perf_counter()
    with torch.no_grad():
        prediction, before, _, _ = problem.data()
        unit = prediction / problem.model.sigma0()

        def objective(log_sigma):
            scores = chi2_groups(unit * math.exp(log_sigma), problem.blocks)
            return float((scores["NC"] + scores["charm"]) / 407)

        current = float(problem.model.log_sigma0)
        current_value = float(before)
        result = minimize_scalar(
            objective,
            bounds=(lower, upper),
            method="bounded",
            options=dict(xatol=2e-13, maxiter=45),
        )
        choices = [
            (current_value, current),
            (objective(lower), lower),
            (objective(upper), upper),
            (result.fun, result.x),
        ]
        best, coordinate = min(choices)
        problem.model.log_sigma0.copy_(problem.r.new_tensor(coordinate))
    return dict(
        before=current_value,
        after=best,
        lower=lower,
        upper=upper,
        chosen_log_sigma0=coordinate,
        evaluations=result.nfev + 2,
        seconds=time.perf_counter() - t,
        additional_BK_forward=0,
    )


def checkpoint(problem, optimizer, source, layer, row, scales, weight, radius):
    return dict(
        format=source["format"],
        phase=4,
        iteration=source["iteration"] + row["update"],
        config=source["config"],
        model_state=problem.model.legacy_state(),
        joint_state=copy.deepcopy(problem.model.state_dict()),
        optimizer_state=copy.deepcopy(optimizer.state_dict()),
        optimizer_coordinates="z, physical_parameters = parent + D*z",
        parameter_scales=scales.detach().cpu(),
        weight=weight,
        radius=radius,
        ordering_weights=layer.weights,
        active_pairs=layer.active,
        relative_gap=0.0,
        row=row,
        N0=problem.model(problem.r).detach().cpu(),
        r=problem.r.cpu(),
        k=layer.bk.k.cpu(),
        **scalar_values(problem),
        source_checkpoint=str(SOURCE / "final.pt"),
        experimental=True,
        historical_gradient_acceptance="unpassed_unchanged",
    )


def verify(problem, layer, root, source, weight):
    """One actual 571/100k validation; subsequent training reuses its gradient."""
    path = root / "validation"
    path.mkdir()
    out, n, go, gs, cot, timing = backward(problem, layer, path / "stage_cache", weight)
    audit = old.initial_audit(problem)
    before = ordering.save_state(path / "stage_cache", problem, out, n, audit, layer)
    replay = out.flow.replay
    baseline = out.full_spectra.detach().clone()
    reference = np.load(SOURCE / "update_10/try_00/full_spectra.npz")["spectrum"]
    baseline_error = float((baseline - layer.bk.k.new_tensor(reference)).abs().max())
    layer.bk.backward_mode = "checkpoint"
    nc = problem.model(problem.r)
    oc = layer(nc, log_c2=problem.model.log_c2, replay=replay)
    checkpoint_forward_error = float((oc.full_spectra.detach() - baseline).abs().max())
    _, _, _, gcoupled, _, ctime = backward(
        problem, layer, path / "checkpoint", weight, prepared=(oc, nc)
    )
    delta = gcoupled - gs
    relative = float(delta.norm() / gs.norm())
    log_relative = float(delta[-2].abs() / gs[-2].abs())
    layer.bk.backward_mode = "stage_cache"
    del oc, nc
    gc.collect()
    with torch.no_grad():
        values = []
        h = 1e-5
        for sign in (1, -1):
            probe = layer(
                n.detach(), log_c2=problem.model.log_c2.detach() + sign * h, replay=replay
            )
            values.append(probe.full_spectra.detach())
            del probe
        fd = float(((values[0] - values[1]) * cot).sum() / (2 * h))
    analytic = float(gs[-2])
    fd_error = abs(fd - analytic)
    fd_pass = fd_error <= 2e-6 + 5e-4 * abs(analytic)
    result = dict(
        source_iteration=source["iteration"],
        archived_spectrum_max_abs=baseline_error,
        checkpoint_forward_max_abs=checkpoint_forward_error,
        full_gradient_max_abs=float(delta.abs().max()),
        full_gradient_relative=relative,
        log_c2_gradient_relative=log_relative,
        analytic_log_c2=analytic,
        fixed_replay_log_c2_fd=fd,
        finite_difference_epsilon=h,
        fd_abs_error=fd_error,
        fd_pass=fd_pass,
        cache_checkpoint_pass=relative < 1e-9 and log_relative < 1e-9,
        fixed_replay="Recorded samples/accepted RK steps; actual loss cotangent frozen",
        loss_active_set_frozen=True,
        UV_masks_frozen=False,
        historical_production_acceptance="unpassed_unchanged",
        stage_cache_timing=timing,
        checkpoint_timing=ctime,
        actual_c2=scalar_values(problem)["C2"],
        adaptation_c2=replay.adaptation_c2,
    )
    old.write(path / "gradient_validation.json", result)
    print("VALIDATION", result, flush=True)
    if not (fd_pass and result["cache_checkpoint_pass"] and baseline_error < 1e-12):
        raise RuntimeError(
            "Minimal scalar validation failed; see retained diagnostic, do not train"
        )
    return (out, n), (go, gs, cot, timing), before


def continue_validation(problem, layer, root, epsilons, *, use_frozen_coupling=False):
    """Retain the failed check and reuse its actual analytic gradient and replay.

    Only the same coupling direction is retried. No replacement training
    gradient is constructed from finite differences.
    """
    path = root / "validation"
    original = json.loads((path / "gradient_validation.json").read_text())
    if not original["cache_checkpoint_pass"] or original["archived_spectrum_max_abs"] != 0:
        raise RuntimeError("Cannot reuse a failed cache/forward comparison")
    state = np.load(path / "stage_cache/state.npz")
    full = np.load(path / "stage_cache/full_spectra.npz")["spectrum"]
    grad = np.load(path / "stage_cache/gradient.npz")
    replay = torch.load(path / "stage_cache/replay.pt", map_location="cpu", weights_only=False).to(
        problem.r.device
    )
    n = problem.model(problem.r)
    assert np.array_equal(n.detach().cpu().numpy(), state["N0"])
    assert replay.adaptation_c2 == scalar_values(problem)["C2"]
    cot = problem.r.new_tensor(grad["full_spectral_cotangent"])
    checks = []
    target = path / "coupling_epsilon_convergence.json"
    frozen = None
    if use_frozen_coupling:
        frozen_path = path / "frozen_coupling/result.json"
        if (path / "frozen_coupling_uv/result.json").exists():
            frozen_path = path / "frozen_coupling_uv/result.json"
        frozen = json.loads(frozen_path.read_text())
        if not frozen["passed"]:
            raise RuntimeError("Frozen-branch coupling derivative also failed; do not train")
        checks = json.loads(target.read_text())["checks"]
    elif target.exists():
        raise FileExistsError("Keep previous convergence results; do not overwrite")
    with torch.no_grad():
        for h in () if use_frozen_coupling else epsilons:
            start = time.perf_counter()
            values = []
            for sign in (1, -1):
                probe = layer(
                    n.detach(), log_c2=problem.model.log_c2.detach() + sign * h, replay=replay
                )
                values.append(probe.full_spectra.detach())
                del probe
            fd = float(((values[0] - values[1]) * cot).sum() / (2 * h))
            analytic = original["analytic_log_c2"]
            error = abs(fd - analytic)
            item = dict(
                epsilon=h,
                analytic=analytic,
                finite_difference=fd,
                absolute_error=error,
                relative_error=error / abs(analytic),
                passed=error <= 2e-6 + 5e-4 * abs(analytic),
                seconds=time.perf_counter() - start,
                sampling_and_steps_frozen=True,
                loss_cotangent_frozen=True,
                UV_masks_frozen=False,
            )
            checks.append(item)
            old.write(
                target,
                dict(
                    original_failed_check=original,
                    checks=checks,
                    tolerance_unchanged=True,
                    additional_BK_backward=0,
                ),
            )
            print("COUPLING_EPSILON", item, flush=True)
    if frozen is None and not checks[-1]["passed"]:
        raise RuntimeError("Smaller-epsilon coupling check still failed; no joint updates")
    # Rehydrate the exact archived baseline for reporting only. Training uses the
    # saved analytic CUDA VJP at this identical parameter point, not a new graph
    # or any finite-difference gradient. Accepted fresh candidates supply graphs.
    flow_y = problem.r.new_tensor(state["flow_y"])
    flow = DifferentiableBKResult(
        problem.r, flow_y, problem.r.new_tensor(state["NrY"]), replay, scalar_values(problem)["C2"]
    )
    spectra = problem.r.new_tensor(full)
    p, m = residuals(spectra[1:], layer.bk.k)
    pp, pm = (torch.stack([focused(row) for row in v]) for v in (p, m))
    pos, mono = pp.sum() + pp.max(), pm.sum() + pm.max()
    primary = json.loads((path / "stage_cache/objectives.json").read_text())["primary"]
    names = (
        "negative_count",
        "floor_violations",
        "positivity_max",
        "strict_violations",
        "monotonicity_max",
        "rising_intervals",
        "flat_intervals",
        "minimum",
    )
    metrics = {key: torch.as_tensor(primary[key], device=problem.r.device) for key in names}
    idx = rapidity_indices(flow_y, layer.bk.targets)
    base = BKSpectralLossResult(
        pos,
        mono,
        pos + mono,
        spectra[1:],
        flow_y[idx],
        idx,
        metrics,
        pp,
        pm,
        flow,
        original["stage_cache_timing"],
    )
    out = layer.compose(base, spectra)
    values = tuple(problem.r.new_tensor(grad[key]) for key in ("original", "spectral"))
    old.write(
        path / "continuation_validation.json",
        dict(
            status=(
                "frozen_branch_minimal_pass_dynamic_replay_failed"
                if frozen is not None
                else "minimal_coupling_check_passed_at_smaller_epsilon"
            ),
            cache_checkpoint_pass=True,
            checks=checks,
            frozen_coupling=frozen,
            original_failure_retained=True,
            historical_acceptance="unpassed_unchanged",
            reused_analytic_gradient=str(path / "stage_cache/gradient.npz"),
        ),
    )
    return (out, n), (*values, cot, original["stage_cache_timing"]), ordering.metrics(out, layer)


def optimize(problem, layer, source, optimizer, root, updates, weight, scales, prepared, gradients):
    from src.feasible import assign, project_direction, vector

    params = params_for(problem)
    history, trials = [], []
    radius = 1.0
    last = None
    for index in range(1, updates + 1):
        started = time.perf_counter()
        path = root / f"update_{index:02d}"
        path.mkdir()
        audit = old.initial_audit(problem)
        if not (audit["passed"] and audit["chi2_cap_pass"]):
            raise RuntimeError("Parent violates unchanged initial guards")
        out, n = prepared
        before = ordering.save_state(path, problem, out, n, audit, layer)
        if gradients is None:
            out, n, go, gs, cot, timing = backward(problem, layer, path, weight, prepared)
        else:
            go, gs, cot, timing = gradients
            gradients = None
            shutil.copy2(root / "validation/stage_cache/gradient.npz", path / "gradient.npz")
            shutil.copy2(root / "validation/stage_cache/backward.json", path / "backward.json")
        scaled_go, scaled_gs = go * scales, gs * scales
        weight = max(weight, 1.1 * float(scaled_go.norm() / scaled_gs.norm()))
        old.write(
            path / "weight_control.json",
            dict(
                weight=weight,
                scaled_original_norm=float(scaled_go.norm()),
                scaled_spectral_norm=float(scaled_gs.norm()),
                additional_BK_backward=0,
            ),
        )
        parent = vector(params).clone()
        parent_scalars = scalar_values(problem)
        snapshot = old.NetworkTransaction(problem.model, optimizer)
        del out, n
        prepared = None
        gc.collect()
        accepted = False
        dynamic = 0
        for trial, (factor, shrink) in enumerate(
            [(1.0, 1.0), (1.0, 0.5), (2.0, 1.0), (4.0, 1.0), (2.0, 0.5), (1.0, 0.25)]
        ):
            tpath = path / f"try_{trial:02d}"
            tpath.mkdir()
            snapshot.restore()
            active_weight = weight * factor
            gz = (go + active_weight * gs) * scales
            offset = 0
            for p in params:
                p.grad = gz[offset : offset + p.numel()].view_as(p).clone()
                offset += p.numel()
            optimizer.step()  # Momentum state is transported into z coordinates.
            proposed = vector(params) - parent
            # D makes raw gradient magnitudes small. Use momentum for direction,
            # and the explicit block trust radii for the trial's magnitude.
            proposed *= radius * shrink / max(float(proposed.norm()), 1e-300)
            assign(params, parent)

            def constraints():
                return torch.cat(
                    (
                        problem.spectrum_projection_constraints(3),
                        problem.model.scalar_constraints(),
                        ((problem.data()[1] - 2.2999) / 2.2999).reshape(1),
                    )
                )

            qp_start = time.perf_counter()
            dz, active = project_direction(
                params,
                proposed,
                constraints,
                active_margin=0.1,
                inward_bias=0.02,
                parameter_scales=scales,
                solver="reduced_qp",
            )
            dz *= min(1.0, radius * shrink / max(float(dz.norm()), 1e-300))
            delta = dz * scales
            predicted = -float((go + active_weight * gs) @ delta)
            pred_spec = -float(gs @ delta)
            rec = dict(
                update=index,
                trial=trial,
                weight=active_weight,
                trust_radius=radius * shrink,
                scaled_step=float(dz.norm()),
                theta_step=float(delta[:-2].norm()),
                log_c2_step=float(delta[-2]),
                log_sigma0_step=float(delta[-1]),
                predicted_joint_decrease=predicted,
                predicted_spectral_decrease=pred_spec,
                active_rows=active,
                QP_s=time.perf_counter() - qp_start,
                parent_scalars=parent_scalars,
            )
            if predicted <= 1e-12 or pred_spec <= 1e-10:
                rec.update(status="rejected_prediction", reasons=["not_a_joint_spectral_descent"])
            else:
                assign(params, parent + delta)
                # At fixed network/C2, profiling reuses one DIS prediction and
                # stays inside this trial's remaining independent scalar radius.
                remaining = math.sqrt(
                    max(0.0, (radius * shrink) ** 2 - float(dz[:-1].square().sum()))
                )
                sigma_lo = max(
                    float(problem.model.log_bounds[1, 0]),
                    float(parent[-1]) - float(scales[-1]) * remaining,
                )
                sigma_hi = min(
                    float(problem.model.log_bounds[1, 1]),
                    float(parent[-1]) + float(scales[-1]) * remaining,
                )
                if sigma_hi > sigma_lo:
                    rec["sigma_profile"] = profile_sigma(problem, sigma_lo, sigma_hi)
                actual_delta = vector(params) - parent
                rec.update(
                    actual_scaled_step=float((actual_delta / scales).norm()),
                    log_sigma0_step=float(actual_delta[-1]),
                    **scalar_values(problem),
                )
                cheap_started = time.perf_counter()
                ca = old.initial_audit(problem)
                bounds_pass = bool((problem.model.scalar_constraints() <= 0).all())
                rec["cheap_audit_s"] = time.perf_counter() - cheap_started
                if not (ca["passed"] and ca["chi2_cap_pass"] and bounds_pass):
                    rec.update(
                        status="rejected_initial",
                        initial=ca,
                        reasons=["initial_or_data_or_scalar_bound"],
                    )
                else:
                    cn = problem.model(problem.r)
                    candidate = layer(cn, log_c2=problem.model.log_c2)
                    dynamic += 1
                    after = ordering.save_state(tpath, problem, candidate, cn, ca, layer)
                    reject, actual = ordering.rejection(
                        before,
                        after,
                        ca,
                        audit["original_loss"],
                        ca["original_loss"],
                        active_weight,
                        layer,
                    )
                    predicted_actual = -float((go + active_weight * gs) @ actual_delta)
                    rec.update(
                        status="rejected_dynamic" if reject else "accepted_experimental",
                        reasons=reject,
                        original_before=audit["original_loss"],
                        original_after=ca["original_loss"],
                        before=before,
                        after=after,
                        actual_joint_decrease=actual,
                        actual_spectral_decrease=before["joint_spectral_loss"]
                        - after["joint_spectral_loss"],
                        predicted_joint_decrease=predicted_actual,
                        rho=actual / predicted_actual,
                        coupling_binding=layer.bk._api.last_coupling_binding,
                        timing=candidate.timing,
                    )
                    if not reject:
                        accepted = True
                        prepared = (candidate, cn)
                        weight = active_weight
                        radius = min(2.0, radius * 1.25) if rec["rho"] > 0.75 else radius
                        rec["elapsed_s"] = time.perf_counter() - started
                        history.append(rec)
                        last = checkpoint(
                            problem, optimizer, source, layer, rec, scales, weight, radius
                        )
                        torch.save(last, tpath / "accepted.pt")
                        torch.save(last, root / "last.pt")
                        old.write(root / "history.json", history)
                    else:
                        del candidate, cn
                        gc.collect()
            rec["elapsed_s"] = time.perf_counter() - started
            old.write(tpath / "decision.json", rec)
            trials.append(dict(path=str(tpath), **rec))
            old.write(root / "trials.json", trials)
            print(
                "CANDIDATE",
                index,
                trial,
                rec["status"],
                rec.get("reasons"),
                rec.get("C2"),
                rec.get("sigma0"),
                flush=True,
            )
            if accepted:
                break
            snapshot.restore()
            if dynamic >= 3:
                break
        if not accepted:
            snapshot.restore()
            old.write(
                root / "stop.json",
                dict(reason="local_joint_search_stalled", effective_updates=len(history)),
            )
            break
    return prepared, history, last


def run(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (root / "input_provenance.json").exists() and not args.continue_validation:
        raise FileExistsError("Preserve the existing experiment; use a fresh output directory")
    old.write(root / "process.json", dict(pid=os.getpid(), status="starting"))
    started = time.perf_counter()
    problem, bk, _, metadata = old.setup()
    source = torch.load(SOURCE / "final.pt", map_location="cpu", weights_only=False)
    assert source["iteration"] == 16
    problem.model.load_state_dict(source["model_state"], strict=True)
    model = problem.model
    conditioning = {}
    for name, value, bounds in (
        ("C2", model.c2(), model.c2_range),
        ("sigma0", model.sigma0(), model.sigma0_range),
    ):
        raw = model.raw_c2 if name == "C2" else model.raw_sigma0
        p = raw.sigmoid()
        conditioning[name] = dict(
            value=float(value.detach()),
            raw=float(raw.detach()),
            bounds=bounds.cpu().tolist(),
            dlog_d_raw=float((bounds.diff()[0] * p * (1 - p) / value).detach()),
        )
    problem.model = PhysicalLogModel(model)
    assert torch.equal(problem.model(problem.r).detach().cpu(), source["N0"])
    assert sum(p.numel() for p in problem.net.parameters()) == 15914
    assert scalar_values(problem) == dict(C2=0.6793682990014769, sigma0=80.0000004)
    layer = JointLoss(
        bk, dict(active_pairs=source["active_pairs"], weights=source["ordering_weights"])
    )
    theta = list(problem.net.parameters())
    optimizer = torch.optim.SGD(theta, lr=1.0, momentum=0.9)
    optimizer.load_state_dict(source["optimizer_state"])
    # Preserve existing network optimizer state under the explicit gradient
    # coordinate change. The two newly unfrozen scalar states start empty.
    for state in optimizer.state.values():
        if "momentum_buffer" in state:
            state["momentum_buffer"].mul_(args.theta_scale)
    optimizer.add_param_group(dict(params=[problem.model.log_c2, problem.model.log_sigma0]))
    scales = torch.cat(
        (
            problem.r.new_full((15914,), args.theta_scale),
            problem.r.new_tensor([args.c2_scale, args.sigma_scale]),
        )
    )
    metadata.update(
        source=str(SOURCE / "final.pt"),
        checkpoint_sha256=old.sha(SOURCE / "final.pt"),
        source_commit="b14a280",
        checkpoint_iteration=16,
        fixed=[],
        optimization_coordinates="theta, log(C2), log(sigma0)",
        scalar_conditioning=conditioning,
        original_loss_cap=2.2999,
        scales=dict(theta=args.theta_scale, log_c2=args.c2_scale, log_sigma0=args.sigma_scale),
        max_updates=args.updates,
        relative_gap=0.0,
        sigma0_in_BK=False,
        original_loss_is_frozen_DIS_proxy=True,
    )
    if args.continue_validation:
        if (root / "history.json").exists():
            raise RuntimeError("Validation recovery cannot restart accepted optimization")
        previous = json.loads((root / "input_provenance.json").read_text())
        assert previous["checkpoint_sha256"] == metadata["checkpoint_sha256"]
        metadata["use_frozen_coupling"] = args.use_frozen_coupling
        old.write(root / f"validation_continuation_{os.getpid()}.json", metadata)
        shutil.copy2(__file__, root / f"executed_validation_continuation_{os.getpid()}.py")
    else:
        old.write(root / "input_provenance.json", metadata)
        shutil.copy2(__file__, root / "executed_driver.py")
    audit = old.initial_audit(problem)
    old.write(root / "initial_audit.json", audit)
    if not (audit["passed"] and audit["chi2_cap_pass"]):
        raise RuntimeError("Restored parent failed original guards")
    # Full original sigma interval diagnostic; undo immediately, no BK evolution.
    saved_sigma = problem.model.log_sigma0.detach().clone()
    sigma_profile = profile_sigma(problem, *map(float, problem.model.log_bounds[1]))
    with torch.no_grad():
        problem.model.log_sigma0.copy_(saved_sigma)
    old.write(root / "sigma_profile_diagnostic.json", sigma_profile)
    if args.continue_validation:
        prepared, gradients, before = continue_validation(
            problem,
            layer,
            root,
            args.coupling_epsilons,
            use_frozen_coupling=args.use_frozen_coupling,
        )
    else:
        prepared, gradients, before = verify(problem, layer, root, source, source["weight"])
    before_spectrum = prepared[0].full_spectra.detach().cpu().numpy()
    prepared, history, last = optimize(
        problem,
        layer,
        source,
        optimizer,
        root,
        args.updates,
        source["weight"],
        scales,
        prepared,
        gradients,
    )
    if last is None:
        old.write(
            root / "status.json",
            dict(status="stalled_no_accepted_candidate", total_s=time.perf_counter() - started),
        )
        return
    # Exactly one high-budget final forward, not part of the training loop.
    bk500 = DifferentiableBKSpectralLoss(
        problem.r,
        bk.k,
        replace(bk.bk_config, MCINTPOINTS=500000),
        plan=bk.plan,
        seed=7,
        backward_mode="stage_cache",
        profile=True,
    )
    high = JointLoss(bk500, dict(active_pairs=layer.active, weights=layer.weights))
    with torch.no_grad():
        n = problem.model(problem.r)
        result = high(n, log_c2=problem.model.log_c2)
        final_audit = old.initial_audit(problem)
        high_metrics = ordering.save_state(
            root / "final_500000", problem, result, n, final_audit, high
        )
    last["final_500000"] = high_metrics
    last["final_initial_audit"] = final_audit
    torch.save(last, root / "final.pt")
    ordering.plot_results(
        root, before_spectrum, result.full_spectra.cpu().numpy(), bk.k.cpu().numpy()
    )
    old.write(
        root / "status.json",
        dict(
            status="complete_experimental",
            effective_updates=len(history),
            dynamic_candidates=sum(
                r["status"] in ("rejected_dynamic", "accepted_experimental")
                for r in __import__("json").loads((root / "trials.json").read_text())
            ),
            final_scalars=scalar_values(problem),
            final_original_loss=final_audit["original_loss"],
            final_initial_passed=final_audit["passed"],
            final_500000=high_metrics,
            total_s=time.perf_counter() - started,
            production_acceptance="unpassed_unchanged",
        ),
    )
    old.write(root / "process.json", dict(pid=os.getpid(), status="finished"))
    print("COMPLETE", len(history), scalar_values(problem), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--updates", type=int, default=5)
    p.add_argument("--theta-scale", type=float, default=0.000125)
    p.add_argument("--c2-scale", type=float, default=0.01)
    p.add_argument("--sigma-scale", type=float, default=0.002)
    p.add_argument("--continue-validation", action="store_true")
    p.add_argument("--use-frozen-coupling", action="store_true")
    p.add_argument("--coupling-epsilons", nargs="+", type=float, default=[3e-6, 1e-6])
    a = p.parse_args()
    try:
        run(a)
    except BaseException:
        a.output.mkdir(parents=True, exist_ok=True)
        (a.output / "failure.txt").write_text(traceback.format_exc())
        old.write(a.output / "status.json", dict(status="failed", error=traceback.format_exc()))
        raise
