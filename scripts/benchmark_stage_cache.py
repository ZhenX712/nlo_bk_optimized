"""One physical input; three adjoints, sparse/dense seeds, one protected update.

Y2 uses the unchanged real five-target spectral Loss. Since the same physical
input has no Y10 violation, the dense test is an explicitly labelled unit
cotangent through its actual Y10 Filon spectrum, never an optimization target.
"""

import argparse
import gc
import json
import time
import traceback
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import constrained_initial_state_optimization as base
import numpy as np
import torch
from multi_rapidity_search import Coordinates, coordinate_scale
from run_lightweight_bk_spectral_loss import jsonable, numbers, policy, save_json, sync
from verify_constrained_candidates import gamma_extrema_audit
from zero_adjoint_diagnostics import reverse_counts

from nlo_torch.bk import differentiable as bk
from nlo_torch.spectral_refiner import DifferentiableBKSpectralLoss

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "results/lightweight_bk_spectral_loss"


def measure(out, loss, variables, skip, retain, name):
    marks = []

    def enter(g):
        sync()
        marks.append(time.perf_counter())
        return g

    handle = out.flow.N.register_hook(enter)
    sync()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    print("BACKWARD START", name, flush=True)
    with reverse_counts(skip) as counts:
        gradient = torch.autograd.grad(loss, variables, retain_graph=retain)
    sync()
    end = time.perf_counter()
    handle.remove()
    assert len(marks) == 1 and all(bool(torch.isfinite(g).all()) for g in gradient)
    assert all(g.norm() > 0 for g in gradient)
    stats = dict(
        counts,
        total_backward_s=end - start,
        bk_backward_s=end - marks[0],
        loss_filon_backward_s=marks[0] - start,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    )
    cpu = tuple(g.detach().cpu() for g in gradient)
    print("BACKWARD DONE", name, stats, flush=True)
    return cpu, stats


def forward(layer, n, *, replay=None):
    calls = dict(rhs=0, grad_rhs=0, cache_frames=0)
    rhs, attach = bk.derivative_components, bk._RK2StageCache.forward

    def count(*a, **kw):
        calls["rhs"] += 1
        calls["grad_rhs"] += int(torch.is_grad_enabled())
        return rhs(*a, **kw)

    def cache(ctx, *a):
        calls["cache_frames"] += 1
        return attach(ctx, *a)

    sync()
    torch.cuda.reset_peak_memory_stats()
    with (
        patch.object(bk, "derivative_components", count),
        patch.object(bk._RK2StageCache, "forward", staticmethod(cache)),
    ):
        out = layer(n, replay=replay)
    sync()
    stats = dict(
        out.timing,
        **calls,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        live_allocated_bytes=torch.cuda.memory_allocated(),
    )
    print("FORWARD DONE", layer.backward_mode, stats, flush=True)
    return out, stats


def compare(reference, actual):
    errors = []
    for a, b in zip(reference, actual, strict=True):
        delta = (a - b).abs()
        l2 = float((a - b).norm())
        norm = float(a.norm())
        maximum = float(delta.max())
        scale = float(a.abs().max())
        errors.append(
            dict(
                maximum_absolute=maximum,
                relative_l2=l2 / norm,
                relative_inf=maximum / scale,
                pointwise_1e11_mismatches=int((delta > 1e-11 + 1e-11 * a.abs()).sum()),
            )
        )
        # Preserve the failed pointwise criterion as data. The native reference
        # itself varies on small components; do not modify or truncate gradients.
        assert l2 <= 1e-11 * max(1.0, norm) and maximum <= 1e-11 * max(1.0, scale)
    return dict(N0=errors[0], network_parameters=errors[1:])


def save_grad(path, gradient):
    np.savez_compressed(
        path,
        N0=gradient[0].numpy(),
        **{f"parameter_{i}": g.numpy() for i, g in enumerate(gradient[1:])},
    )


def protected_update(output, r, k, n0, gN, config, obj, layer, before):
    model = base.FullGridLogits(n0)
    probes = []
    for f in sorted((OLD / "update_01").glob("try_0[012]/candidate.npz")):
        peaks = []
        gamma_extrema_audit(r.cpu(), torch.from_numpy(np.load(f)["N0"]), failed_log_r=peaks)
        probes.extend(np.add.outer(peaks, np.linspace(-0.002, 0.002, 101)).ravel())
    constraints = base.InitialConstraints(r, n0, obj, extra_log_r=probes)
    audit = constraints.audit(n0)
    assert audit["passed"] and int(model.active.sum()) == 566
    g = torch.autograd.grad((model() * gN).sum(), model.logits)[0].detach()
    jac = torch.autograd.grad(model().sum(), model.logits)[0].detach()
    scale = coordinate_scale(jac, n0, model.active, "B")
    start = time.perf_counter()
    p, qi = base.projected_direction(
        Coordinates(model, scale), constraints, g * scale, 2e-5, output / "qp"
    )
    du = torch.zeros_like(g)
    du[model.active] = scale[model.active] * p
    candidate = torch.func.functional_call(model, {"logits": model.logits.detach() + du}).detach()
    safe, initial, failures = constraints.guards(candidate, audit, baseline_n=n0)
    extrema = gamma_extrema_audit(r.cpu(), candidate.cpu())
    delta = candidate - n0
    assert safe and extrema["passed"] and delta.norm() <= 2e-5
    predicted = float(-(gN * delta).sum())
    with torch.no_grad():
        out = layer(candidate)
    after = jsonable(numbers(out))
    reasons = policy(before, after)
    actual = before["total"] - after["total"]
    result = dict(
        status="accepted_experimental" if actual > 0 and not reasons else "rejected",
        before=before,
        after=after,
        predicted=predicted,
        actual=actual,
        rho=actual / predicted,
        initial=initial,
        gamma_extrema=extrema,
        failures=failures,
        reasons=reasons,
        delta_N_l2=float(delta.norm()),
        qp_s=qi["seconds"],
        total_qp_candidate_s=time.perf_counter() - start,
        candidate_forward=out.timing,
    )
    save_json(output / "update.json", result)
    np.savez_compressed(
        output / "update.npz",
        r=r.cpu().numpy(),
        k=k.cpu().numpy(),
        C2=config.C2,
        N0_before=n0.cpu().numpy(),
        N0_after=candidate.cpu().numpy(),
        NrY=out.flow.N.cpu().numpy(),
        y=out.flow.y.cpu().numpy(),
        spectra=out.spectra.cpu().numpy(),
    )
    assert result["status"] == "accepted_experimental"
    print("ONE UPDATE", result, flush=True)


def load_grad(path):
    z = np.load(path)
    return tuple(torch.from_numpy(z[key]) for key in ["N0", *[f"parameter_{i}" for i in range(4)]])


def run(output, resume=False):
    output.mkdir(exist_ok=True, parents=True)
    if (output / "checkpoint_forward.json").exists() and not resume:
        raise ValueError("Use a fresh output directory; never overwrite results")
    r, _, k, config, _, obj, _ = base.setup(ROOT / "results/constrained_gradient_optimization")
    config = replace(config, MCINTPOINTS=100000)
    src = np.load(OLD / "input.npz")
    n0 = r.new_tensor(src["N0"])
    assert torch.equal(r.cpu(), torch.from_numpy(src["r"]))
    assert torch.equal(k.cpu(), torch.from_numpy(src["k"])) and config.C2 == float(src["C2"])
    torch.manual_seed(29)
    net = torch.nn.Sequential(
        torch.nn.Linear(1, 8, device=r.device, dtype=r.dtype),
        torch.nn.Tanh(),
        torch.nn.Linear(8, 1, device=r.device, dtype=r.dtype),
    )
    features = r.log()[:, None]
    anchor = net(features).detach().clone()
    active = r.new_tensor(src["active"], dtype=torch.bool)

    def network_input():
        raw = net(features).flatten()
        n = n0 + torch.where(active, 1e-3 * n0 * (1 - n0) * (raw - anchor.flatten()), 0.0)
        assert torch.equal(n.detach(), n0)
        return n

    reference = {}
    records = json.loads((output / "comparison.json").read_text()) if resume else {}
    checkpoint_plan = torch.load(output / "replay.pt", weights_only=False) if resume else None
    baseline = None
    dense_weight = torch.cos(k.log()) / (1 + k)
    dense_weight = dense_weight / dense_weight.norm()
    for mode in ("checkpoint", "stage_cache"):
        layer = DifferentiableBKSpectralLoss(
            r, k, config, plan=obj.plan, profile=True, backward_mode=mode
        )
        n = network_input()
        previous = output / f"{mode}_forward.json"
        rebuilding = resume and previous.exists()
        if rebuilding:
            stored = json.loads(previous.read_text())
            out, reconstructed = forward(layer, n, replay=checkpoint_plan.to(r.device))
            fw = stored["forward"]
            # JSON object keys are strings; epoch IDs are integers in memory.
            assert json.loads(json.dumps(out.flow.replay.metadata())) == stored["replay"]
            z = np.load(output / "baseline.npz")
            assert torch.equal(out.flow.N.detach().cpu(), torch.from_numpy(z["NrY"]))
            assert torch.equal(out.spectra.detach().cpu(), torch.from_numpy(z["spectra"]))
            save_json(
                output / f"{mode}_reconstruction_{time.time_ns()}.json",
                dict(
                    forward=reconstructed,
                    original_forward_timing_reused=True,
                    trajectory_equal=True,
                    spectra_equal=True,
                ),
            )
        else:
            print("FRESH ADAPTIVE FORWARD", mode, flush=True)
            out, fw = forward(layer, n)
        metadata = out.flow.replay.metadata()
        if mode == "checkpoint":
            checkpoint_plan = out.flow.replay.to("cpu")
            if not rebuilding:
                torch.save(checkpoint_plan, output / "replay.pt")
            baseline = jsonable(numbers(out))
            if not rebuilding:
                save_json(
                    output / "input.json",
                    dict(
                        source=str(OLD / "input.npz"),
                        C2=config.C2,
                        seed=7,
                        MC=100000,
                        nodes=571,
                        k_nodes=8002,
                        target_rapidities=layer.targets,
                        network=str(net),
                        network_seed=29,
                        network_scope=(
                            "Fixed-anchor FP64 MLP reproduces the exact archived N0; not trained"
                        ),
                        dense_scope=(
                            "Y10 unit cotangent through actual spectrum; "
                            "not a physical Loss or optimization target"
                        ),
                    ),
                )
                np.savez_compressed(
                    output / "baseline.npz",
                    r=src["r"],
                    k=src["k"],
                    N0=src["N0"],
                    y=out.flow.y.cpu().numpy(),
                    NrY=out.flow.N.detach().cpu().numpy(),
                    spectra=out.spectra.detach().cpu().numpy(),
                )
        else:
            assert checkpoint_plan.metadata() == metadata
            z = np.load(output / "baseline.npz")
            assert torch.equal(out.flow.N.detach().cpu(), torch.from_numpy(z["NrY"]))
            assert torch.equal(out.spectra.detach().cpu(), torch.from_numpy(z["spectra"]))
        if not rebuilding:
            save_json(previous, dict(forward=fw, replay=metadata, metrics=numbers(out)))
        assert fw["rhs"] == 5 * (len(out.flow.replay.steps) + out.flow.replay.rejected)
        assert fw["cache_frames"] == (len(out.flow.replay.steps) if mode == "stage_cache" else 0)
        losses = {
            "Y2_real_five_target_loss": out.total_loss,
            "Y10_unit_spectral_cotangent": (out.spectra[-1] * dense_weight).sum(),
        }
        assert all(float(v.detach()) == 0 for v in out.per_rapidity_positivity[1:])
        assert all(float(v.detach()) == 0 for v in out.per_rapidity_monotonicity[1:])
        variants = ("original", "zero_skip") if mode == "checkpoint" else ("stage_cache",)
        for case, loss in losses.items():
            for variant in variants:
                grad_path = output / f"{case}_{variant}_gradient.npz"
                if resume and variant in records.get(case, {}) and grad_path.exists():
                    grads = load_grad(grad_path)
                    if variant == "original":
                        reference[case] = grads
                    records[case][variant]["gradient_error"] = compare(reference[case], grads)
                    print("REUSE completed VJP", case, variant, flush=True)
                    continue
                retain = not (case == "Y10_unit_spectral_cotangent" and variant == variants[-1])
                grads, stats = measure(
                    out,
                    loss,
                    (n, *net.parameters()),
                    variant != "original",
                    retain,
                    case + "/" + variant,
                )
                save_grad(output / f"{case}_{variant}_gradient.npz", grads)
                if variant == "original":
                    reference[case] = grads
                error = compare(reference[case], grads)
                record = dict(
                    backward=stats,
                    forward=fw,
                    gradient_error=error,
                    forward_backward_s=sum(fw[v] for v in ("bk_forward_s", "filon_s", "loss_s"))
                    + stats["total_backward_s"],
                )
                records.setdefault(case, {})[variant] = record
                save_json(output / "comparison.json", records)
                assert stats["rhs_recomputations"] == (
                    0 if variant == "stage_cache" else 4 * stats["executed"]
                )
                assert stats["k1_vjp"] == stats["shared_k2_kf_vjp"] == 4 * stats["executed"]
        del out, losses, n, loss, grads
        gc.collect()
    # Explicit full-grid fixed-replay cache check, using the exact baseline plan.
    plan = checkpoint_plan.to(r.device)
    n = network_input()
    out, fw = forward(layer, n, replay=plan)
    z = np.load(output / "baseline.npz")
    assert torch.equal(out.flow.N.detach().cpu(), torch.from_numpy(z["NrY"]))
    assert torch.equal(out.spectra.detach().cpu(), torch.from_numpy(z["spectra"]))
    assert fw["rhs"] == 4 * len(plan.steps) and fw["cache_frames"] == len(plan.steps)
    grads, stats = measure(
        out, out.total_loss, (n, *net.parameters()), True, False, "fixed_replay/stage_cache"
    )
    fresh = np.load(output / "Y2_real_five_target_loss_stage_cache_gradient.npz")
    expected = tuple(
        torch.from_numpy(fresh[key]) for key in ["N0", *[f"parameter_{i}" for i in range(4)]]
    )
    replay_error = compare(expected, grads)
    save_json(
        output / "fixed_replay.json",
        dict(
            forward=fw,
            backward=stats,
            gradient_error=replay_error,
            trajectory_equal=True,
            spectra_equal=True,
        ),
    )
    del out, n, grads, plan
    gc.collect()
    gN = r.new_tensor(fresh["N0"])
    protected_update(output, r, k, n0, gN, config, obj, layer, baseline)
    save_json(
        output / "status.json",
        dict(
            completed=True,
            experimental=True,
            normwise_agreement=True,
            strict_pointwise_mismatches={
                case: {
                    variant: row["gradient_error"]["N0"]["pointwise_1e11_mismatches"]
                    for variant, row in variants.items()
                }
                for case, variants in records.items()
            },
            historical_acceptance_gate="unchanged; not passed",
            default_mode="checkpoint",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/rk_stage_caching")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        run(args.output, args.resume)
    except BaseException:
        args.output.mkdir(exist_ok=True, parents=True)
        save_json(
            args.output / f"failure_{time.time_ns()}.json", dict(traceback=traceback.format_exc())
        )
        raise
