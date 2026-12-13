"""One step13 forward, two reverse sweeps, one protected dynamic update.

Only a one-checkpoint stage-storage diagnostic follows. No HERA, Gauss, multi-
seed, long-rapidity or historical acceptance runs are performed here.
"""

import argparse
import math
import time
import traceback
from dataclasses import replace
from pathlib import Path

import constrained_initial_state_optimization as base
import numpy as np
import torch
from multi_rapidity_search import Coordinates, coordinate_scale
from run_lightweight_bk_spectral_loss import numbers, policy, save_json, sync
from verify_constrained_candidates import gamma_extrema_audit
from zero_adjoint_diagnostics import reverse_counts

from nlo_torch.bk import differentiable as bk
from nlo_torch.spectral_refiner import DifferentiableBKSpectralLoss

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "results/lightweight_bk_spectral_loss"


def measure(out, variables, skip):
    print("START REVERSE", "zero-skip" if skip else "original complete sweep", flush=True)
    marks = []

    def enter(g):
        sync()
        marks.append(time.perf_counter())
        return g

    handle = out.flow.N.register_hook(enter)
    torch.cuda.reset_peak_memory_stats()
    sync()
    started = time.perf_counter()
    with reverse_counts(skip) as counts:
        gradient = torch.autograd.grad(out.total_loss, variables, retain_graph=not skip)
    sync()
    ended = time.perf_counter()
    handle.remove()
    assert len(marks) == 1
    assert all(bool(torch.isfinite(g).all()) for g in gradient)
    stats = dict(
        counts,
        total_backward_s=ended - started,
        bk_backward_s=ended - marks[0],
        filon_loss_backward_s=marks[0] - started,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    )
    print("REVERSE", "zero-skip" if skip else "original", stats, flush=True)
    return gradient, stats


def stage_memory(flow, n0, config, output):
    """Existing one-checkpoint recompute versus an ordinary retained-stage graph.

    Same prepared 100k geometry, 571 nodes, first accepted h, four real RHS calls.
    This does not alter any solver policy or implement a new adjoint.
    """
    step = flow.replay.steps[0]
    prepared = flow.replay.epochs[step.epoch].prepared
    r = flow.r
    rows, values, grads = [], [], []
    for mode in ("checkpoint", "retained_stage_graph"):
        n = n0.detach().clone().requires_grad_()
        c = r.new_tensor(math.log(config.C2))
        saved = {}

        def pack(t):
            storage = t.untyped_storage()
            saved[(str(t.device), storage.data_ptr())] = storage.nbytes()
            return t

        def rhs(value, coupling=c):
            return bk.derivative_components(
                r,
                value,
                config,
                prepared,
                log_c2=coupling,
                _host_c2=config.C2,
                radial_order=flow.replay.radial_order,
                angular_order=flow.replay.angular_order,
            )[3]

        torch.cuda.reset_peak_memory_stats()
        sync()
        before = torch.cuda.memory_allocated()
        start = time.perf_counter()
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            if mode == "checkpoint":
                value = bk._RK2Checkpoint.apply(
                    n,
                    c,
                    r,
                    prepared,
                    config,
                    step.h,
                    flow.replay.radial_order,
                    flow.replay.angular_order,
                    "adaptive",
                    config.C2,
                    None,
                )
            else:
                value = bk._two_halves(n, step.h, rhs)
        sync()
        end_forward = time.perf_counter()
        allocated = torch.cuda.memory_allocated() - before
        gradient = torch.autograd.grad(value.sum(), n)[0]
        sync()
        end_backward = time.perf_counter()
        values.append(value.detach().cpu())
        grads.append(gradient.detach().cpu())
        rows.append(
            dict(
                mode=mode,
                forward_s=end_forward - start,
                backward_s=end_backward - end_forward,
                forward_live_increment_bytes=allocated,
                unique_forward_saved_storage_bytes=sum(saved.values()),
                saved_storages=len(saved),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            )
        )
        del n, c, value, gradient
    torch.testing.assert_close(values[0], values[1], rtol=0, atol=0)
    torch.testing.assert_close(grads[0], grads[1], rtol=1e-11, atol=1e-11)
    extra = max(
        0, rows[1]["forward_live_increment_bytes"] - rows[0]["forward_live_increment_bytes"]
    )
    free, total = torch.cuda.mem_get_info()
    result = dict(
        measurements=rows,
        nodes=len(r),
        samples=config.MCINTPOINTS,
        checkpoint_h=step.h,
        checkpoint_count=len(flow.replay.steps),
        marginal_live_bytes_per_checkpoint=extra,
        all_checkpoint_linear_memory_estimate_bytes=extra * len(flow.replay.steps),
        cuda_free_bytes=free,
        cuda_total_bytes=total,
        gradient_max_abs_error=float((grads[0] - grads[1]).abs().max()),
        scope=(
            "One checkpoint diagnostic only; linear extrapolation is not a full-trajectory "
            "benchmark. No new stage-caching adjoint implemented."
        ),
    )
    save_json(output / "stage_memory.json", result)
    print("STAGE MEMORY", result, flush=True)


def run(output):
    output.mkdir(exist_ok=True, parents=True)
    if (output / "baseline.npz").exists():
        raise ValueError("Use a fresh output directory; results are never overwritten")
    r, _, k, config, physics, obj, _ = base.setup(
        ROOT / "results/constrained_gradient_optimization"
    )
    config = replace(config, MCINTPOINTS=100000)
    z = np.load(OLD / "input.npz")
    assert np.array_equal(r.cpu().numpy(), z["r"]) and np.array_equal(k.cpu().numpy(), z["k"])
    assert config.C2 == float(z["C2"]) and config.MCINTPOINTS == 100000
    model = base.FullGridLogits(r.new_tensor(z["N0"]))
    assert int(model.active.sum()) == 566
    layer = DifferentiableBKSpectralLoss(r, k, config, plan=obj.plan, profile=True)
    n = model()
    print("ONE FRESH FORWARD, adaptive Ymax=10, all five spectra", flush=True)
    out = layer(n)
    before = numbers(out)
    old = np.load(OLD / "baseline/state.npz")
    parity = dict(
        trajectory_equal=torch.equal(out.flow.N.detach().cpu(), torch.from_numpy(old["NrY"])),
        spectrum_equal=torch.equal(out.spectra.detach().cpu(), torch.from_numpy(old["spectra"])),
        trajectory_max_abs_error=float(
            (out.flow.N.detach().cpu() - torch.from_numpy(old["NrY"])).abs().max()
        ),
    )
    save_json(
        output / "baseline.json",
        dict(
            metrics=before,
            forward=out.timing,
            parity=parity,
            replay=out.flow.replay.metadata(),
            input_source=str(OLD.relative_to(ROOT)),
        ),
    )
    np.savez_compressed(
        output / "baseline.npz",
        r=z["r"],
        k=z["k"],
        C2=config.C2,
        N0=z["N0"],
        y=out.flow.y.cpu().numpy(),
        NrY=out.flow.N.detach().cpu().numpy(),
        spectrum=out.spectra.detach().cpu().numpy(),
    )
    full, full_stats = measure(out, (n, model.logits), False)
    fast, fast_stats = measure(out, (n, model.logits), True)
    errors = []
    for a, b in zip(full, fast, strict=True):
        errors.append(
            dict(
                maximum_absolute=float((a - b).abs().max()),
                relative_l2=float((a - b).norm() / a.norm()),
                elementwise_equal=torch.equal(a, b),
            )
        )
    np.savez_compressed(
        output / "gradients.npz",
        full_N0=full[0].cpu().numpy(),
        skip_N0=fast[0].cpu().numpy(),
        full_logits=full[1].cpu().numpy(),
        skip_logits=fast[1].cpu().numpy(),
    )
    comparison = dict(
        full=full_stats,
        zero_skip=fast_stats,
        gradient_errors=errors,
        gradient_norm=float(fast[0].norm()),
        forward=out.timing,
        bk_backward_speedup=full_stats["bk_backward_s"] / fast_stats["bk_backward_s"],
        total_backward_speedup=full_stats["total_backward_s"] / fast_stats["total_backward_s"],
    )
    forward_s = sum(out.timing.values())
    comparison.update(
        original_cycle_s=forward_s + full_stats["total_backward_s"],
        skipping_cycle_s=forward_s + fast_stats["total_backward_s"],
        cycle_speedup=(forward_s + full_stats["total_backward_s"])
        / (forward_s + fast_stats["total_backward_s"]),
    )
    save_json(output / "comparison.json", comparison)
    for a, b in zip(full, fast, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-11, atol=1e-11)
    assert fast_stats["executed"] + fast_stats["skipped"] == len(out.flow.replay.steps)
    assert fast_stats["k1_vjp"] == fast_stats["shared_k2_kf_vjp"] == 4 * fast_stats["executed"]
    assert parity["trajectory_equal"] and parity["spectrum_equal"]
    print("COMPARISON PASSED", comparison, flush=True)

    # Reuse known continuous-gamma separating probes from the SAME input's
    # previous failures. No new initial-state screening or BK run is involved.
    probes = []
    for p in sorted((OLD / "update_01").glob("try_0[012]/candidate.npz")):
        peaks = []
        gamma_extrema_audit(r.cpu(), torch.from_numpy(np.load(p)["N0"]), failed_log_r=peaks)
        if peaks:
            probes.extend(np.add.outer(peaks, np.linspace(-0.002, 0.002, 101)).ravel())
    constraints = base.InitialConstraints(r, n.detach(), obj, extra_log_r=probes)
    initial = constraints.audit(n.detach())
    assert initial["passed"]
    jac = torch.autograd.grad(model().sum(), model.logits)[0].detach()
    scale = coordinate_scale(jac, n.detach(), model.active, "B")
    white = Coordinates(model, scale)
    start = time.perf_counter()
    p, info = base.projected_direction(white, constraints, fast[1] * scale, 2e-5, output / "qp")
    du = torch.zeros_like(jac)
    du[model.active] = scale[model.active] * p
    candidate = torch.func.functional_call(model, {"logits": model.logits.detach() + du}).detach()
    safe, audit, failures = constraints.guards(candidate, initial, baseline_n=n.detach())
    extrema = gamma_extrema_audit(r.cpu(), candidate.cpu())
    assert safe and extrema["passed"] and float((candidate - n.detach()).norm()) <= 2e-5
    delta = candidate - n.detach()
    predicted = [float(-(g[0] * delta).sum()) for g in (full, fast)]
    guard_time = time.perf_counter() - start
    print("ONE FRESH CANDIDATE FORWARD; initial guards passed", flush=True)
    with torch.no_grad():
        after = layer(candidate)
    after_metrics = numbers(after)
    from run_lightweight_bk_spectral_loss import jsonable

    reasons = policy(jsonable(before), jsonable(after_metrics))
    actual = float(out.total_loss.detach() - after.total_loss)
    update = dict(
        status="accepted_experimental" if not reasons and actual > 0 else "rejected",
        before=before,
        after=after_metrics,
        predicted_full=predicted[0],
        predicted_skip=predicted[1],
        actual_decrease=actual,
        rho=actual / predicted[1],
        reasons=reasons,
        delta_N_l2=float(delta.norm()),
        delta_N_linf=float(delta.abs().max()),
        initial=audit,
        gamma_extrema=extrema,
        initial_failures=failures,
        qp_and_initial_guard_s=guard_time,
        qp_s=info["seconds"],
        candidate_forward=after.timing,
        measured_update_cycle_s=fast_stats["total_backward_s"] + time.perf_counter() - start,
        scope=(
            "One experimental main-budget dynamic update; no high-budget/multi-seed certification"
        ),
    )
    save_json(output / "update.json", update)
    np.savez_compressed(
        output / "update.npz",
        r=z["r"],
        k=z["k"],
        C2=config.C2,
        N0_before=z["N0"],
        N0_after=candidate.cpu().numpy(),
        du=du.cpu().numpy(),
        delta_N=delta.cpu().numpy(),
        y=after.flow.y.cpu().numpy(),
        NrY=after.flow.N.cpu().numpy(),
        spectrum=after.spectra.cpu().numpy(),
    )
    assert update["status"] == "accepted_experimental"
    print("UPDATE", update, flush=True)
    stage_memory(out.flow, n.detach(), config, output)
    save_json(
        output / "status.json",
        dict(
            experimental=True,
            completed=True,
            historical_acceptance_gate="unchanged; not passed",
            single_update=update["status"],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/zero_adjoint_skipping")
    args = parser.parse_args()
    try:
        run(args.output)
    except Exception:
        args.output.mkdir(exist_ok=True, parents=True)
        save_json(args.output / "failure.json", dict(traceback=traceback.format_exc()))
        raise
