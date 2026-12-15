"""Phase4 rolling accepted secants with lazy true-BK gradient corrections."""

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

import continue_phase2_spectral_training as cont
import numpy as np
import phase2_spectral_restoration as run
import phase4_history_extrapolation as ex
import phase4_network_finetuning as old
import torch
from phase4_fit_safety import normal_candidates, restoration_candidates

from nlo_torch.spectral_refiner import DifferentiableBKSpectralLoss

BASE = run.OUTPUT.parent / "phase4_history_extrapolation"
PROBE = BASE.with_name(BASE.name + "_probe78")
OUT = BASE.with_name("phase4_rolling_history")
MARGIN = 1e-5
START = 79


def read(file):
    return json.loads(file.read_text())


def load(file, device="cpu"):
    return torch.load(file, map_location=device, weights_only=False)


def persist(data, path):
    temp = path.with_suffix(".writing")
    torch.save(data, temp)
    temp.replace(path)


def configure(problem, bk, state):
    problem.config = copy.deepcopy(state["config"])
    problem.model.load_state_dict(state["joint_state"])
    problem.model.log_c2.requires_grad_(False)
    problem.model.log_sigma0.requires_grad_(False)
    assert problem.net is problem.model.amplitude_network
    assert sum(p.numel() for p in problem.net.parameters()) == 15914
    assert not problem.config["constraints"]["log_curvature"]["enabled"]
    assert cont.fit_limits(problem) == dict(NC=2.3, charm=3.0, total=2.2999)
    assert state["spectral_constraint_config"] == run.constraint_config()
    assert torch.equal(problem.model(problem.r).detach(), state["N0"])
    assert torch.equal(problem.r, state["r"]) and torch.equal(bk.k, state["k"])
    assert float(problem.model.c2()) == state["C2"]
    assert float(problem.model.sigma0()) == state["sigma0"]
    assert bk.bk_config.MCINTPOINTS == 100000 and bk.seed == 7
    assert bk.backward_mode == "stage_cache"
    bk.bk_config = replace(bk.bk_config, C2=state["C2"])
    layer = run.SixRapidityLoss(bk, problem)
    layer.calibration = copy.deepcopy(state["calibration"])
    assert layer.smooth_certificate is None
    return layer


def joint(problem):
    return torch.cat(
        [p.detach().reshape(-1) for p in problem.net.parameters()]
        + [problem.model.log_c2.detach().reshape(1), problem.model.log_sigma0.detach().reshape(1)]
    ).clone()


def roll(window, iteration, value):
    if iteration != window[-1][0] + 1:
        raise ValueError("Only contiguous accepted updates can advance the window")
    return [*window[-5:], (iteration, value.detach().clone())]


def secant(window, length=5):
    w = window[-length - 1 :]
    if len(w) != length + 1 or any(b[0] != a[0] + 1 for a, b in zip(w, w[1:])):
        raise ValueError("Missing accepted updates")
    return (w[-1][1] - w[0][1]) / length


def verify_state(problem, directory, c2, sigma):
    with np.load(directory / "state.npz") as arrays:
        assert np.array_equal(problem.model(problem.r).detach().cpu().numpy(), arrays["N0"])
        assert float(arrays["C2"]) == float(problem.model.c2()) == c2
        assert float(problem.model.sigma0()) == sigma
        assert np.array_equal(problem.r.cpu().numpy(), arrays["r"])
    rep = read(directory / "replay.json")
    assert rep["seed"] == 7 and rep["maxy"] == 10 and rep["method"] == "adaptive"
    assert rep["adaptation_c2"] == c2 and int(rep["config"]["MCINTPOINTS"]) == 100000


def archive_probe(root, problem, bk):
    """Recover original FP64 tensors, including the last five accepted increments."""
    device = problem.r.device
    source = load(BASE / "final.pt", device)
    result = read(PROBE / "result.json")
    assert source["accepted"] and source["iteration"] == 78
    assert result["source_hash"] == old.sha(BASE / "final.pt")
    assert result["main_budget_pass"] and not result["reasons"] and not result["high_budget_check"]
    assert result["before"] == source["metrics"] and source["final_500000"]["passed"]
    layer = configure(problem, bk, source)
    rows = read(BASE / "history.json")[-5:]
    assert [r["iteration"] for r in rows] == list(range(74, 79))
    window, provenance = [], []
    for row in rows:
        folder = Path(row["path"])
        assert read(folder / "decision.json") == row and row["reasons"] == []
        assert row["status"] == "accepted_low_pending_final_high"
        assert not run.rejection(row["before"], row["after"], row["initial"])
        file = folder.parent / f"mixed_{row['history_weight']:g}" / "provisional.pt"
        problem.model.load_state_dict(load(file, device)["joint_state"])
        verify_state(problem, folder, row["C2"], row["sigma0"])
        window.append((row["iteration"], joint(problem)))
        provenance.append(
            dict(
                iteration=row["iteration"],
                decision=str(folder / "decision.json"),
                params=str(file),
                sha256=old.sha(file),
            )
        )
    assert ex.identical(problem.model.state_dict(), source["joint_state"])
    folder = PROBE / "trial_2"
    probe = load(folder / "provisional.pt", device)
    problem.model.load_state_dict(probe["joint_state"])
    verify_state(problem, folder, result["C2"], result["sigma0"])
    assert torch.equal(joint(problem)[:-2] - window[-1][1][:-2], probe["corrected_direction"])
    window = roll(window, START, joint(problem))
    audit = cont.initial_audit(problem)
    assert not cont.cheap_reasons(audit)
    for k in ("NC", "charm", "original_loss"):
        assert math.isclose(audit[k], result["original_audit"][k], abs_tol=1e-12, rel_tol=0)
    with np.load(folder / "full_spectra.npz") as data:
        assert np.array_equal(bk.k.cpu().numpy(), data["k"])
        assert np.array_equal(data["y"], run.Y)
        spectrum = problem.r.new_tensor(data["spectrum"])
        assert torch.equal(problem.model(problem.r).detach(), problem.r.new_tensor(data["N0"]))
    with np.load(folder / "state.npz") as data:
        assert np.array_equal(data["spectrum"], spectrum.cpu().numpy())
        assert np.all(np.isfinite(data["NrY"]))
        assert np.allclose(data["flow_y"][::10], run.Y, atol=1e-12, rtol=0)
    m = result["after"]
    assert read(folder / "objectives.json") == m
    terms = layer.terms(spectrum)
    assert all(
        abs(float(x) - m[k]) < 1e-12
        for x, k in zip(terms[:3], ("total_loss", "positivity_loss", "monotonicity_loss"))
    )
    audited_metrics = run.spectrum_metrics(spectrum, bk.k)
    assert audited_metrics == {k: m[k] for k in audited_metrics}
    assert not run.rejection(source["metrics"], m, audit)
    start = root / "start"
    shutil.copytree(folder, start)
    shutil.copy2(PROBE / "result.json", root / "probe_result.json")
    shutil.copy2(PROBE / "probe.py", root / "probe_source.py")
    decision = dict(
        read(folder / "cheap.json"),
        iteration=START,
        status="accepted_primary_only",
        provisional=False,
    )
    old.write(start / "decision.json", decision)
    tmp = root / "source.tmp"
    saved = cont.save_state(
        problem,
        source,
        layer,
        audit,
        m,
        1,
        source["controller"]["next_trust_radius"],
        tmp,
        start,
        source_checkpoint=BASE / "final.pt",
    )
    saved.update(
        accepted_primary=True,
        accepted=False,
        experiment=root.name,
        acceptance_scope="Validated 100k only. No 500k run for iteration79.",
        rolling_window=window,
        rolling_controller=dict(multiplier=2.0, length=5),
        high_reference_iteration=78,
    )
    saved["controller"]["C2"] = "rolling log increments and derivative-free trials"
    persist(saved, root / "source_iteration79.pt")
    tmp.unlink()
    meta = dict(
        source_commit="31780e4",
        source_iteration=79,
        start=str(root / "source_iteration79.pt"),
        sha256=old.sha(root / "source_iteration79.pt"),
        prior_checkpoint=str(BASE / "final.pt"),
        prior_sha256=result["source_hash"],
        probe_params_sha256=old.sha(folder / "provisional.pt"),
        probe_replay_sha256=old.sha(start / "replay.pt"),
        history=provenance,
        measured_primary=m["total_loss"],
        initial_C2=result["C2"],
        initial_sigma0=result["sigma0"],
        high_reference_iteration=78,
        MC=100000,
        seed=7,
        FP64=True,
        internal_fit_margin=MARGIN,
        fit_limits=cont.fit_limits(problem),
        source_config=run.constraint_config(),
        initial_native_calls=0,
    )
    old.write(root / "input_provenance.json", meta)
    print(
        "ARCHIVED_79",
        m["total_loss"],
        result["C2"],
        result["sigma0"],
        audit["original_loss"],
        audit["NC"],
        audit["charm"],
        flush=True,
    )
    return saved


def bind(problem, model):
    # Keep the accepted model untouched while a separate copy is projected/tested.
    problem.model = model
    problem.net = model.amplitude_network


def guarded(problem, audit):
    reasons = cont.cheap_reasons(audit)
    if not bool((problem.model.scalar_constraints() <= 0).all()):
        reasons.append("scalar_bounds")
    if not bool(torch.isfinite(joint(problem)).all()):
        reasons.append("nonfinite_parameters")
    return reasons


def propose(problem, parent, step, folder, radius):
    """Use the joint scalar proposal as the start of the original sigma profile."""
    origin = parent["log_sigma0"]
    c = float(parent["log_c2"] + step[-2])
    s = float(origin + step[-1])
    lower, upper = map(float, problem.model.log_bounds[1])
    if not float(problem.model.log_bounds[0, 0]) <= c <= float(problem.model.log_bounds[0, 1]):
        return dict(record=dict(reasons=["C2_bounds"]))
    # The scalar profile searches the entire allowed sigma0 interval.
    initial = dict(parent, log_sigma0=origin.new_tensor(min(upper, max(lower, s))))
    spec = ex.extrapolated_candidate(
        problem, initial, step[:-2], float(step[-2]), 1.0, folder, radius
    )
    r = spec["record"]
    r.update(proposed_log_sigma0=s, delta_log_sigma0=float(spec["state"]["log_sigma0"] - origin))
    problem.model.load_state_dict(parent)
    return spec


def rolling_trials(window, multiplier, width):
    d = secant(window, width)
    yield multiplier, width, d * multiplier
    yield multiplier / 2, width, d * (multiplier / 2)
    # On conflict, discard the older part of the window.
    if width > 2:
        yield min(1.0, multiplier / 2), 2, secant(window, 2) * min(1.0, multiplier / 2)


def advance_controls(family, multiplier, width, attempt):
    if family != "history":
        return 1.0, 2
    if attempt > 1:
        return min(2.0, multiplier), 2
    return min(4.0, multiplier + 1 if multiplier >= 1 else 2 * multiplier), min(5, width + 1)


def corrected(problem, parent, window, grad, original, radius, path, history):
    """Build several feasible directions from the same parent gradient."""
    p = path / "qp"
    problem.model.load_state_dict(parent)
    try:
        normals = normal_candidates(problem, grad, original, parent, radius, [MARGIN], p)
    except (RuntimeError, FloatingPointError) as exc:
        if "QP" not in str(exc):
            raise
        old.write(p / "failure.json", dict(error=str(exc)))
        normals = []
    problem.model.load_state_dict(parent)
    recent = secant(window, 2)
    full = secant(window)
    # Avoid multiplying an already extrapolated recent step a second time.
    unit = recent / max(1.0, abs(float(recent[-2])) / 0.00225)
    if normals:
        nn = normals[0]["direction"]
        for scale, d in [
            (1.0, unit),
            (0.5, unit),
            (0.0, unit),
            (0.25, unit),
            (-0.5, unit),
            (0.5, full / max(1.0, abs(float(full[-2])) / 0.00225)),
        ]:
            mixed = d * scale
            mixed[:-2] += nn
            yield "gradient", scale, 2 if d is unit else 5, mixed
    # Alternate fallback when the fit or charm cap limits joint motion.
    problem.model.load_state_dict(parent)
    try:
        recovery = restoration_candidates(
            problem, original, parent, radius, path / "fit_recovery", MARGIN, spectral_gradient=grad
        )
    except (RuntimeError, FloatingPointError) as exc:
        if "QP" not in str(exc):
            raise
        old.write(path / "fit_recovery_failure.json", dict(error=str(exc)))
        recovery = []
    problem.model.load_state_dict(parent)
    preferred = 1 if float(full[-2]) >= 0 else -1
    for spec in sorted(recovery, key=lambda a: -preferred * a["record"]["delta_log_c2"]):
        step = torch.cat(
            [
                spec["direction"],
                torch.stack([spec["state"][k] - parent[k] for k in ("log_c2", "log_sigma0")]),
            ]
        )
        yield "fit_recovery", 1.0, 0, step


def stats(trials, gradients, history, elapsed):
    dyn = [t for t in trials if t["BK_forward"]]
    table = {}
    for t in trials:
        group = t["family"]
        if group == "history":
            group += f"_{t['multiplier']:g}x"
        count = table.setdefault(group, dict(attempts=0, forward=0, accepted=0))
        count["attempts"] += 1
        count["forward"] += int(t["BK_forward"])
        count["accepted"] += int(t["accepted"])
    for v in table.values():
        v["rate_per_forward"] = v["accepted"] / v["forward"] if v["forward"] else None
        v["rate_per_trial"] = v["accepted"] / v["attempts"]
    gain = sum(t["actual_decrease"] for t in history)
    return dict(
        by_strategy=table,
        accepted_updates=len(history),
        candidate_forwards=len(dyn),
        rejected_dynamic=sum(not t["accepted"] for t in dyn),
        cheap_rejections=len(trials) - len(dyn),
        gradient_forwards=sum(not g["reused_forward"] for g in gradients),
        native_backwards=len(gradients),
        backward_seconds=sum(g["backward_seconds"] for g in gradients),
        elapsed_training_s=elapsed,
        loss_decrease=gain,
        loss_decrease_per_minute=60 * gain / elapsed if elapsed else 0.0,
        seconds_per_update=elapsed / len(history) if history else None,
    )


def save_point(root, problem, source, layer, record, count, window, control, high=None):
    archive = Path(record["path"])
    tmp = root / "point.writing"
    state = cont.save_state(
        problem,
        source,
        layer,
        record["initial"],
        record["after"],
        count,
        control["radius"],
        tmp,
        archive,
        high=high,
        source_checkpoint=root / "source_iteration79.pt",
    )
    state.update(
        experiment=root.name,
        accepted_primary=True,
        rolling_window=window,
        rolling_controller=control,
        high_reference_iteration=78,
    )
    state["controller"]["C2"] = "rolling log increments and derivative-free trials"
    if high:
        state["high_budget_archive"] = str(root / "final_500000")
        path = root / ("final.pt" if high["passed"] else "failed_high_budget_candidate.pt")
    else:
        path = root / "last.pt"
    persist(state, path)
    tmp.unlink()
    if not high and count % 5 == 0:
        folder = root / "checkpoints"
        folder.mkdir(exist_ok=True)
        shutil.copy2(path, folder / f"iteration_{START + count:03d}.pt")
    return state


def run_experiment(root, updates):
    start = time.perf_counter()
    old.write(root / "status.json", dict(status="initializing", pid=os.getpid(), requested=updates))
    problem, bk, _, _ = run.setup()
    if not (root / "source_iteration79.pt").exists():
        archive_probe(root, problem, bk)
    meta = read(root / "input_provenance.json")
    assert old.sha(root / "source_iteration79.pt") == meta["sha256"]
    source = load(root / "source_iteration79.pt", problem.r.device)
    layer = configure(problem, bk, source)
    assert source["accepted_primary"] and source["iteration"] == START
    assert source["spectral_gradient"] is None
    window = source["rolling_window"]
    assert torch.equal(window[-1][1], joint(problem))
    radius = float(source["controller"]["next_trust_radius"])
    alpha, width = 2.0, 5
    metrics = source["metrics"]
    prepared = None
    trials, history, grads = [], [], []
    for name in ("trials", "history", "gradients"):
        old.write(root / f"{name}.json", [])
    stop = "budget_reached"
    print("START", START, metrics["total_loss"], "goal", START + updates, flush=True)

    def status(phase, **extra):
        data = stats(trials, grads, history, time.perf_counter() - start)
        old.write(
            root / "status.json",
            dict(
                data,
                status=phase,
                pid=os.getpid(),
                requested=updates,
                iteration=START + len(history),
                spectral_loss=metrics["total_loss"],
                last_accepted=str(root / ("last.pt" if history else "source_iteration79.pt")),
                **extra,
            ),
        )

    for u in range(1, updates + 1):
        tick = time.perf_counter()
        path = root / f"update_{u:02d}"
        path.mkdir()
        accepted_model = problem.model
        parent = copy.deepcopy(accepted_model.state_dict())
        work = copy.deepcopy(accepted_model)
        bind(problem, work)
        good = None
        attempt = 0
        seen = []
        fresh_grad = None
        dynamic_rejects = 0

        def proposals():
            nonlocal prepared, fresh_grad
            for mult, n, d in rolling_trials(window, alpha, width):
                if dynamic_rejects >= 2:
                    break
                yield "history", mult, n, d
            # Rebind the actual graph owner, never a trial whose parameters have changed.
            bind(problem, accepted_model)
            assert torch.equal(joint(problem), window[-1][1])
            bk.bk_config = replace(bk.bk_config, C2=float(problem.model.c2()))
            status("gradient_correction", reuse_accepted_graph=prepared is not None)
            out, n0, g = run.backward_point(problem, layer, path / "gradient", prepared)
            assert abs(float(out.total_loss.detach()) - metrics["total_loss"]) < 1e-10
            info = read(path / "gradient/backward.json")
            grads.append(
                dict(
                    info,
                    iteration=START + u - 1,
                    reused_forward=prepared is not None,
                    gradient_path=str(path / "gradient/gradient.npz"),
                )
            )
            old.write(root / "gradients.json", grads)
            fresh_grad = START + u - 1
            prepared = None
            del out, n0
            gc.collect()
            bind(problem, work)
            with np.load(path / "gradient/gradient.npz") as arrays:
                original = problem.r.new_tensor(arrays["original"])
            yield from corrected(problem, parent, window, g, original, radius, path, history)

        for family, mult, nwin, step in proposals():
            attempt += 1
            folder = path / f"candidate_{attempt:02d}"
            folder.mkdir()
            problem.model.load_state_dict(parent)
            try:
                spec = propose(problem, parent, step, folder / "projection", radius)
            except (RuntimeError, FloatingPointError) as exc:
                if "QP" not in str(exc):
                    raise
                spec = dict(record=dict(reasons=[str(exc)]))
            r = dict(
                spec["record"],
                family=family,
                kind=family,
                iteration=START + u,
                path=str(folder),
                attempt=attempt,
                multiplier=mult,
                window_length=nwin,
                history_iterations=[i for i, _ in window[-nwin - 1 :]] if nwin else [],
                gradient_iteration=fresh_grad,
                accepted=False,
                BK_forward=False,
                proposed_delta_log_C2=float(step[-2]),
                proposed_delta_log_sigma0=float(step[-1]),
            )
            if not r["reasons"]:
                problem.model.load_state_dict(spec["state"])
                audit = cont.initial_audit(problem)
                r["initial"] = audit
                r["reasons"] = guarded(problem, audit)
                if audit["original_loss"] > run.CAP - MARGIN + 1e-12:
                    r["reasons"].append("search_reserve")
                v = joint(problem)
                if any(torch.equal(v, other) for other in seen):
                    r["reasons"].append("duplicate_candidate")
            if not r["reasons"]:
                seen.append(v)
                bk.bk_config = replace(bk.bk_config, C2=r["C2"])
                status(
                    "candidate_forward",
                    family=family,
                    attempt=attempt,
                    multiplier=mult,
                    proposed_C2=r["C2"],
                    original_loss=audit["original_loss"],
                )
                print(
                    "FORWARD",
                    u,
                    attempt,
                    family,
                    mult,
                    r["C2"],
                    audit["original_loss"],
                    audit["NC"],
                    audit["charm"],
                    flush=True,
                )
                ft = time.perf_counter()
                n = problem.model(problem.r)
                out = layer(n)
                old.sync()
                elapsed = time.perf_counter() - ft
                after = run.save_point(folder, problem, out, n, audit, layer)
                binding = bk._api.last_coupling_binding
                assert binding["evaluated_c2"] == binding["adaptation_c2"] == r["C2"]
                assert torch.isfinite(out.spectra).all() and math.isfinite(after["total_loss"])
                reasons = run.rejection(metrics, after, audit)
                r.update(
                    BK_forward=True,
                    forward_seconds=elapsed,
                    after=after,
                    before=metrics,
                    coupling_binding=binding,
                    reasons=reasons,
                    accepted=not reasons,
                    actual_decrease=metrics["total_loss"] - after["total_loss"],
                    peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                )
                if reasons:
                    dynamic_rejects += 1
                else:
                    good = (out, n)
                del out, n
            r.update(
                status="accepted_primary"
                if r["accepted"]
                else ("rejected_dynamic" if r["BK_forward"] else "rejected_cheap"),
                provisional=not r["accepted"],
                step_seconds=time.perf_counter() - tick,
            )
            trials.append(r)
            old.write(folder / "decision.json", r)
            old.write(root / "trials.json", trials)
            print(
                "DECISION",
                u,
                attempt,
                r["status"],
                r.get("actual_decrease"),
                r["reasons"],
                flush=True,
            )
            if good:
                break
        if not good:
            bind(problem, accepted_model)
            stop = "no_candidate_passed_rolling_and_gradient_search"
            break
        prepared = good
        history.append(r)
        metrics = r["after"]
        window = roll(window, START + u, joint(problem))
        alpha, width = advance_controls(family, mult, nwin, attempt)
        control = dict(multiplier=alpha, length=width, radius=radius)
        save_point(root, problem, source, layer, r, u, window, control)
        r["step_seconds"] = time.perf_counter() - tick
        old.write(path / "accepted.json", r)
        old.write(root / "history.json", history)
        status("accepted", next_multiplier=alpha, next_width=width)
        print(
            "ACCEPTED",
            START + u,
            metrics["total_loss"],
            metrics["negative_count"],
            metrics["ordering"]["0_2"]["violations"],
            "seconds",
            r["step_seconds"],
            flush=True,
        )
    prepared = good = None
    gc.collect()
    performance = stats(trials, grads, history, time.perf_counter() - start)
    old.write(root / "performance.json", performance)
    status("final_500000", stop=stop)
    finish(root, problem, bk, source, layer, history, window, meta, performance, stop, start)


def finish(root, problem, bk, source, layer, history, window, meta, performance, stop, start):
    high_reference = load(BASE / "final.pt")
    assert old.sha(BASE / "final.pt") == meta["prior_sha256"]
    assert high_reference["final_500000"]["passed"]
    before = high_reference["final_500000"]["after"]
    hbk = DifferentiableBKSpectralLoss(
        problem.r,
        bk.k,
        replace(bk.bk_config, MCINTPOINTS=500000, C2=float(problem.model.c2())),
        plan=bk.plan,
        seed=7,
        profile=True,
        backward_mode="stage_cache",
    )
    hl = run.SixRapidityLoss(hbk, problem)
    hl.calibration = copy.deepcopy(source["calibration"])
    audit = cont.initial_audit(problem)
    assert not guarded(problem, audit)
    with (root / "high_started.json").open("x") as f:
        json.dump(dict(iteration=START + len(history), C2=float(problem.model.c2())), f)
    print("FINAL_500000", START + len(history), flush=True)
    ft = time.perf_counter()
    with torch.no_grad():
        n = problem.model(problem.r)
        out = hl(n)
        old.sync()
        after = run.save_point(root / "final_500000", problem, out, n, audit, hl)
        assert torch.isfinite(out.spectra).all()
        assert hl.forward_calls == 1 and math.isfinite(after["total_loss"])
    reasons = run.rejection(before, after, audit)
    high = dict(
        executed=True,
        passed=not reasons,
        reasons=reasons,
        before=before,
        after=after,
        reference=high_reference["high_budget_archive"],
        reference_iteration=78,
        seconds=time.perf_counter() - ft,
        coupling_binding=hbk._api.last_coupling_binding,
    )
    old.write(root / "high_budget_validation.json", high)
    record = history[-1] if history else read(root / "start/decision.json")
    if not history:
        record.update(path=str(root / "start"), initial=audit, after=source["metrics"])
    current = load(root / "last.pt") if history else source
    control = current["rolling_controller"]
    control.setdefault("radius", current["controller"]["next_trust_radius"])
    state = save_point(root, problem, source, layer, record, len(history), window, control, high)
    assert ex.identical(
        state["joint_state"],
        load(root / "last.pt", problem.r.device)["joint_state"]
        if history
        else source["joint_state"],
    )
    total = time.perf_counter() - start
    summary = dict(
        performance,
        status="complete_experimental",
        iteration=START + len(history),
        requested=read(root / "process.json")["requested"],
        stop=stop,
        total_seconds=total,
        final_high_forwards=1,
        high_pass=high["passed"],
        high_reasons=reasons,
        high_seconds=high["seconds"],
        spectral_loss=record["after"]["total_loss"],
        high_loss=after["total_loss"],
        initial_loss=source["metrics"]["total_loss"],
        final_primary_archive=record["path"],
        final_audit=audit,
        C2=state["C2"],
        sigma0=state["sigma0"],
        acceptance_gate="unpassed_unchanged",
        loss_decrease_per_minute_including_high=performance["loss_decrease"] * 60 / total,
    )
    old.write(root / "status.json", summary)
    print("FINISHED", summary["iteration"], stop, high["passed"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--updates", type=int, default=30)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(exist_ok=True, parents=True)
    lock = (root / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (root / "process.json").exists() or (root / "high_started.json").exists():
        raise FileExistsError("Existing run already owns this archive")
    old.write(
        root / "process.json",
        dict(
            pid=os.getpid(),
            requested=args.updates,
            started_epoch=time.time(),
            driver_sha=old.sha(__file__),
        ),
    )
    shutil.copy2(__file__, root / "executed_driver.py")
    try:
        run_experiment(root, args.updates)
    except BaseException:
        (root / "failure.txt").write_text(traceback.format_exc())
        old.write(
            root / "failure.json",
            dict(
                status="interrupted_or_failed",
                saved_last=(root / "last.pt").exists(),
                at=time.time(),
            ),
        )
        raise


if __name__ == "__main__":
    main()
