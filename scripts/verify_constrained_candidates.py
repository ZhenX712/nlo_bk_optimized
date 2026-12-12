"""Accepted constrained directions: exact replay descent and fresh repeat timing."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from constrained_initial_state_optimization import (
    DEFAULT,
    PREVIOUS,
    InitialConstraints,
    amplitude_from_active,
    atomic_json,
    forward,
    projected_direction,
    restoration_loss,
    setup,
)
from scipy.interpolate import PPoly, make_interp_spline


def gamma_extrema_audit(r, n, *, failed_log_r=None):
    spline = make_interp_spline(np.log(r.cpu().numpy()), np.log(n.cpu().numpy()), k=5)
    lo, hi = np.log(1e-5), np.log(1e3)
    roots = PPoly.from_spline(spline).derivative(3).roots(extrapolate=False)
    points = np.unique(
        np.r_[
            lo,
            hi,
            spline.t[(spline.t >= lo) & (spline.t <= hi)],
            roots[np.isfinite(roots) & (roots >= lo) & (roots <= hi)],
        ]
    )
    prime = 0.5 * spline(points, 2)
    index = prime.argmax()
    if failed_log_r is not None:
        failed_log_r.extend(points[prime > 1e-12].tolist())
    return dict(
        maximum_gamma_prime=float(prime[index]),
        r_at_max=float(np.exp(points[index])),
        extrema_or_knots=len(points),
        violations=int((prime > 1e-12).sum()),
        passed=bool(np.all(prime <= 1e-12)),
    )


@torch.no_grad()
def verify(output, projected_fd=True):
    output = Path(output)
    r, n0, k, bk, config, obj, model = setup(output)
    history = json.loads((output / "restoration.json").read_text())
    destination = output / "candidate_replay_checks"
    destination.mkdir(exist_ok=True)
    result = (
        json.loads((destination / "checks.json").read_text())
        if (destination / "checks.json").exists()
        else {
            "experimental": True,
            "checks": [],
            "scope": "Frozen sampling/importance/accepted steps for replay and FD; fresh repeat runs full adaptive/importance adaptation; unchanged production UV cuts",
        }
    )
    cached_checks = {item["update"]: item for item in result["checks"]}
    previous_z = torch.zeros_like(model.logits)
    previous_plan = PREVIOUS / "cross_mc100000_seed7_initial/replay.pt"
    if not previous_plan.exists():
        previous_plan = output / "analysis_mc100000/baseline/replay.pt"
    for step in history["iterations"]:
        accepted = next((t for t in step["trials"] if t.get("accepted")), None)
        if accepted is None:
            break
        index = step["iteration"]
        folder = output / f"update_{index:02d}"
        flow_folder = folder / f"trial_{accepted['radius']:g}_{accepted['alpha']:g}"
        state = torch.load(folder / "accepted.pt", weights_only=False)
        signature = hashlib.sha256(state["N0"].numpy().tobytes()).hexdigest()
        gamma_audit = gamma_extrema_audit(r, state["N0"])
        assert gamma_audit["passed"], (
            "Candidate fails original gamma-prime threshold between validation probes"
        )
        if index in cached_checks:
            old = cached_checks[index]
            assert (
                old["before"] == step["before"]["focused"]
                and old["fresh_after"] == accepted["after"]["focused"]
            ), "Cached accepted-history mismatch"
            assert old.get("candidate_sha256", signature) == signature, "Cached candidate mismatch"
            old.update(candidate_sha256=signature, gamma_continuous_extrema=gamma_audit)
            atomic_json(destination / "checks.json", result)
            previous_z = state["logits"].cuda()
            previous_plan = flow_folder / "replay.pt"
            continue
        candidate = state["N0"].cuda()
        plan = torch.load(previous_plan, weights_only=False).to("cuda")
        _, s, timing = forward(r, candidate, bk, 100000, 7, obj, replay=plan)
        replay_loss = float(restoration_loss(s, obj))
        before = step["before"]["focused"]
        item = dict(
            update=index,
            before=before,
            replay_after=replay_loss,
            replay_decrease=before - replay_loss,
            candidate_sha256=signature,
            gamma_continuous_extrema=gamma_audit,
            predicted_decrease=accepted["predicted_decrease"],
            replay_descends=replay_loss < before,
            replay_timing=timing,
            fresh_after=accepted["after"]["focused"],
            fresh_decrease=accepted["actual_decrease"],
        )
        if index == 0 and projected_fd:
            p = state["projected_direction"].cuda()
            p = p / p.norm()
            projection = torch.load(
                folder / f"projection_{accepted['radius']:g}.pt", weights_only=False
            )
            g = projection["gradient"].cuda()[model.active]
            analytic = float(g @ p)
            eps = 1e-5
            values = []
            for sign in (1, -1):
                n = amplitude_from_active(model, previous_z[model.active] + sign * eps * p)
                _, spectra, _ = forward(r, n, bk, 100000, 7, obj, replay=plan)
                values.append(float(restoration_loss(spectra, obj)))
            fd = (values[0] - values[1]) / (2 * eps)
            item["projected_direction_FD"] = dict(
                eps=eps,
                analytic=analytic,
                FD=fd,
                error=fd - analytic,
                passed=abs(fd - analytic) <= 2e-6 + 5e-4 * abs(analytic),
                values=values,
            )
        if index == 0:
            # The first run lost only timing when the record writer raised.
            # Measure a true fresh repeat and check the complete trajectory.
            fresh, ss, repeat_timing = forward(r, candidate, bk, 100000, 7, obj)
            expected = torch.load(flow_folder / "state.pt", weights_only=False)
            equal = torch.equal(fresh.N.cpu(), expected["NrY"])
            item["fresh_repeat"] = dict(
                **repeat_timing,
                trajectory_bitwise_equal=equal,
                max_trajectory_difference=float((fresh.N.cpu() - expected["NrY"]).abs().max()),
                loss=float(restoration_loss(ss, obj)),
                same_accepted_steps=fresh.replay.metadata()["steps"]
                == torch.load(flow_folder / "replay.pt", weights_only=False).metadata()["steps"],
            )
            assert equal, "Fresh repeat of accepted nominal trajectory is not bitwise equal"
            atomic_json(flow_folder / "fresh_repeat_timing.json", item["fresh_repeat"])
        result["checks"].append(item)
        atomic_json(destination / "checks.json", result)
        print(item, flush=True)
        assert item["replay_descends"], (
            "Accepted fresh descent failed its exact baseline replay descent"
        )
        previous_z = state["logits"].cuda()
        previous_plan = flow_folder / "replay.pt"
    result["complete_for_current_history"] = len(result["checks"]) == history["accepted_updates"]
    atomic_json(destination / "checks.json", result)


def complete_after_gradients(output):
    """Reuse exact next-before VJPs and compute the final accepted-state VJP."""
    output = Path(output)
    history = json.loads((output / "restoration.json").read_text())
    r, n0, k, bk, config, obj, model = setup(output)
    records = []
    for index in range(history["accepted_updates"]):
        folder = output / f"update_{index:02d}"
        accepted = torch.load(folder / "accepted.pt", weights_only=False)
        next_before = output / f"update_{index + 1:02d}/before/state.pt"
        if next_before.exists():
            state = torch.load(next_before, weights_only=False)
            assert torch.equal(state["N0"], accepted["N0"])
            gn, gz = state["gradient_N0"], state["gradient_logits"]
            record = dict(
                update=index,
                source=str(next_before),
                after_state_gradient=True,
                exact_after_matches_next_before=True,
                loss=history["iterations"][index + 1]["before"]["focused"],
                N0_norm=float(gn.norm()),
                logit_norm=float(gz[model.active.cpu()].norm()),
            )
        else:
            with torch.no_grad():
                model.logits.copy_(accepted["logits"].cuda())
            n = model()
            trial = next(t for t in history["iterations"][index]["trials"] if t.get("accepted"))
            plan = torch.load(
                folder / f"trial_{trial['radius']:g}_{trial['alpha']:g}/replay.pt",
                weights_only=False,
            ).to("cuda")
            f, s, timing = forward(r, n, bk, 100000, 7, obj, replay=plan, gradient=True)
            assert torch.equal(f.N.detach().cpu(), accepted["NrY"])
            loss = restoration_loss(s, obj)
            import time

            start = time.perf_counter()
            gn, gz = torch.autograd.grad(loss, (n, model.logits))
            torch.cuda.synchronize()
            record = dict(
                update=index,
                source="fresh final accepted-state analytical VJP on exact accepted replay",
                after_state_gradient=True,
                trajectory_bitwise_equal=True,
                loss=float(loss.detach()),
                N0_norm=float(gn.norm()),
                logit_norm=float(gz[model.active].norm()),
                backward_s=time.perf_counter() - start,
                complete_peak_bytes=torch.cuda.max_memory_allocated(),
                **timing,
            )
            gn, gz = gn.cpu(), gz.cpu()
        assert gn.dtype == gz.dtype == torch.float64 and bool(
            torch.isfinite(gn).all() & torch.isfinite(gz).all()
        )
        torch.save(
            dict(N0=accepted["N0"], gradient_N0=gn, gradient_logits=gz, record=record),
            folder / "after_gradients.pt",
        )
        np.savez_compressed(
            folder / "after_gradients_portable.npz",
            N0=accepted["N0"].numpy(),
            gradient_N0=gn.detach().numpy(),
            gradient_logits=gz.detach().numpy(),
            r=r.cpu().numpy(),
        )
        records.append(record)
        atomic_json(
            output / "after_gradients.json",
            dict(
                experimental=True,
                records=records,
                step_source_label="accepted.pt gradient_N0 is the preceding step-source gradient; after_gradients.pt and after_gradients_portable.npz are evaluated at its saved accepted N0",
            ),
        )
        print(record, flush=True)


def benchmark_projections(output):
    """Measured independent repeats of each exact saved full-dimensional QP."""
    import time

    output = Path(output)
    r, n0, k, bk, config, obj, model = setup(output)
    constraints = InitialConstraints(r, n0, obj)
    history = json.loads((output / "restoration.json").read_text())
    records = []
    folder = output / "projection_repeats"
    folder.mkdir(exist_ok=True)
    for step in history["iterations"]:
        trial = next((t for t in step["trials"] if t.get("accepted")), None)
        if trial is None:
            continue
        index = step["iteration"]
        source = output / f"update_{index:02d}/projection_{trial['radius']:g}.pt"
        old = torch.load(source, weights_only=False)
        with torch.no_grad():
            model.logits.copy_(old["logits"].cuda())
        before = model().detach()
        audit = constraints.audit(before)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        direction, info = projected_direction(
            model,
            constraints,
            old["gradient"].cuda(),
            trial["radius"],
            folder / f"update_{index:02d}",
        )
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        candidate = amplitude_from_active(
            model, model.logits[model.active].detach() + direction
        ).detach()
        safe, _, failures = constraints.guards(candidate, audit, baseline_n=before)
        record = dict(
            update=index,
            seconds=seconds,
            peak_bytes=torch.cuda.max_memory_allocated(),
            source=str(source),
            direction_bitwise_equal=torch.equal(direction.cpu(), old["projected"]),
            maximum_direction_difference=float((direction.cpu() - old["projected"]).abs().max()),
            nonlinear_initial_guards_pass=safe,
            failures=failures,
            working_rows=info["working_rows"],
            scope="Independent QP replay benchmark; original optimization wall time was not retrospectively estimated",
        )
        records.append(record)
        atomic_json(output / "projection_repeats.json", dict(experimental=True, records=records))
        print(record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(DEFAULT))
    parser.add_argument("--skip-projected-fd", action="store_true")
    parser.add_argument("--complete-after-gradients", action="store_true")
    parser.add_argument("--benchmark-projections", action="store_true")
    args = parser.parse_args()
    if args.benchmark_projections:
        benchmark_projections(args.output)
    elif args.complete_after_gradients:
        complete_after_gradients(args.output)
    else:
        verify(args.output, not args.skip_projected_fd)
