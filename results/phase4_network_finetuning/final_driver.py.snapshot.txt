"""Experimental phase4: the trained phase3 NN + one real five-Y BK loss.

The source checkpoint's Stage B data objective and initial guards are reused.
No BK solver, physical kernel, or acceptance gate is changed by this script.
"""

import argparse
import copy
import gc
import hashlib
import importlib
import json
import shutil
import sys
import time
import traceback
from dataclasses import fields, replace
from pathlib import Path
from types import MethodType

import numpy as np
import torch

from nlo_torch.bk.config import BKConfig
from nlo_torch.spectral_refiner import DifferentiableBKSpectralLoss

ROOT = Path(__file__).resolve().parents[1]
FORMAL = Path("/home/a/xie/nlobk_formal/3phase_gamma_flexible")
SOURCE = FORMAL / "results/gamma1_scalar01_seed_22/phase2_restart_y0_logconcave/phase3"
OUTPUT = SOURCE.parent / "phase4"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jsonable(value):
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(path.suffix + ".tmp")
    staged.write_text(json.dumps(jsonable(value), indent=2, allow_nan=False) + "\n")
    staged.replace(path)


def sync():
    torch.cuda.synchronize()


def flatten(values):
    return torch.cat([v.reshape(-1) for v in values])


class NetworkTransaction:
    """A rejected proposal restores the network AND optimizer, including momentum."""

    def __init__(self, model, optimizer):
        self.model, self.optimizer = model, optimizer
        self.model_state = copy.deepcopy(model.state_dict())
        self.optimizer_state = copy.deepcopy(optimizer.state_dict())

    def restore(self):
        self.model.load_state_dict(self.model_state, strict=True)
        self.optimizer.load_state_dict(copy.deepcopy(self.optimizer_state))
        self.optimizer.zero_grad(set_to_none=True)


def rejection_reasons(before, after, initial, old_original, new_original, weight):
    reasons = []
    if not initial["passed"] or not initial["chi2_cap_pass"]:
        reasons.append("original_initial_hard_conditions")
    if not after["total"] < before["total"]:
        reasons.append("BK_loss_not_decreased")
    if not new_original + weight * after["total"] < old_original + weight * before["total"]:
        reasons.append("combined_loss_not_decreased")
    for i, y in enumerate(before["y"]):
        for metric in [
            "floor_violations",
            "strict_violations",
            "rising_intervals",
            "flat_intervals",
        ]:
            if after[metric][i] > before[metric][i]:
                reasons.append(f"Y{y}_{metric}_increased")
        for metric in ["per_positivity", "per_monotonicity"]:
            if after[metric][i] > before[metric][i]:
                reasons.append(f"Y{y}_{metric}_increased")
    return reasons


def setup():
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(4)
    sys.path.insert(0, str(FORMAL))
    sys.path.insert(0, str(FORMAL / "checks"))
    # Frozen source and installed original code must agree before using imports.
    sources = {}
    for folder, names in [
        (
            "src",
            [
                "model.py",
                "emulators.py",
                "objective.py",
                "trainer.py",
                "fourier.py",
                "validation.py",
                "spectral_curvature.py",
                "spectral_policy.py",
            ],
        ),
        ("checks", ["reference_initial_spectrum.py"]),
    ]:
        for name in names:
            original = SOURCE / "training_source" / folder / name
            current = FORMAL / folder / name
            if sha(original) != sha(current):
                raise ValueError(f"Original training source changed: {name}")
            sources[f"{folder}/{name}"] = sha(original)
    ref = importlib.import_module("reference_initial_spectrum")
    original = importlib.import_module("src.model")
    saved = torch.load(SOURCE / "last.pt", map_location="cpu", weights_only=False)
    config = copy.deepcopy(saved["config"])
    config["device"] = "cuda"
    problem = ref.ReferenceProblem(config)
    problem.model.load_state_dict(saved["model_state"], strict=True)
    # Network parameters only: both archived nuisance scalars remain identical.
    problem.model.raw_c2.requires_grad_(False)
    problem.model.raw_sigma0.requires_grad_(False)
    assert problem.net is problem.model.amplitude_network
    assert isinstance(problem.model, original.InverseModel)
    assert config["constraints"]["positivity_y"] == [0]
    assert config["constraints"]["monotonicity_y"] == [0]
    assert config["constraints"]["log_curvature"]["rapidities"] == [0]

    # Reuse the exact original Y0 reference subtraction and all original guards.
    # Other rows are unused by the source's Y0-only initial inequalities.
    def initial_spectra(self, k=None):
        op = self.operator(k)
        key = id(op)
        if key not in self.reference_operators:
            o = self.reference_options
            self.reference_operators[key] = ref.ReferenceInitial(
                op, self.r.detach().cpu().numpy(), o["nu"], o["Q"]
            )
        log_n = self.net.log_amplitude_from_logr(self.r.log())
        first = self.reference_operators[key](log_n)
        return torch.cat((first[None], first.new_zeros((len(self.ys) - 1, len(first)))), dim=0)

    problem.spectra = MethodType(initial_spectra, problem)
    raw = json.loads((SOURCE / "bk_evolution_k1fin_corrected/run_config.json").read_text())[
        "bk_settings"
    ]
    defaults = BKConfig()
    args = {}
    for field in fields(defaults):
        value, old = raw[field.name], getattr(defaults, field.name)
        if hasattr(old, "name"):
            value = type(old)[value.rsplit(".", 1)[-1]]
        if isinstance(old, tuple):
            value = tuple(value)
        args[field.name] = value
    bk = replace(BKConfig(**args), MCINTPOINTS=100000)
    assert bk.C2 == float(problem.model.c2().detach())
    r, k = problem.r, problem.operator().k
    with np.load(SOURCE / "predictions.npz") as a:
        assert np.array_equal(r.cpu().numpy(), a["BK_r"])
        assert np.array_equal(k.cpu().numpy(), a["k"])
        with torch.no_grad():
            error = float(
                (problem.model(r).cpu() - torch.from_numpy(a["BK_log_N"][0]).exp()).abs().max()
            )
        assert error < 1e-14
    layer = DifferentiableBKSpectralLoss(
        r, k, bk, seed=7, backward_mode="stage_cache", profile=True
    )
    metadata = dict(
        experimental=True,
        phase=4,
        solver_commit="43064dd",
        source=str(SOURCE / "last.pt"),
        checkpoint_sha256=sha(SOURCE / "last.pt"),
        checkpoint_iteration=saved["iteration"],
        C2=bk.C2,
        sigma0=float(problem.model.sigma0().detach()),
        source_code_sha256=sources,
        N0_export_max_abs_error=error,
        original_loss="Unchanged phase3 Stage B correlated chi2/407 using frozen DIS",
        source_data_quality_pass=saved["row"]["data_quality_pass"],
        source_NC=saved["row"]["NC"],
        source_charm=saved["row"]["charm"],
        training_network_parameters=sum(p.numel() for p in problem.net.parameters()),
        target_rapidities=layer.targets,
        samples=100000,
        seed=7,
        fixed=["C2", "sigma0"],
        backward_mode=layer.backward_mode,
        acceptance_gate_changed=False,
        true_DIS_or_HERA_refit=False,
    )
    return problem, layer, saved, metadata


@torch.no_grad()
def initial_audit(problem):
    from src.validation import validate_structure

    values = problem.protected_residuals(3)
    maximum = {k: float(v.max()) for k, v in values.items()}
    structure = validate_structure(
        problem.net,
        problem.config["evaluation"].get("training_validation_points", 513),
        gamma_cap=problem.config["physics"]["gamma_max"],
    )
    _, chi, nc, charm = problem.data()
    domain = problem.input_domain()
    n = problem.model(problem.r)
    finite = bool(torch.isfinite(n).all())
    constraints_pass = all(v <= 0 for v in maximum.values())
    return dict(
        passed=constraints_pass
        and structure["passed"]
        and structure["gamma_conditions_pass"]
        and domain["passed"]
        and finite
        and bool((n.diff() >= 0).all()),
        residual_max=maximum,
        structure=structure,
        input_domain=domain,
        original_loss=float(chi),
        NC=float(nc),
        charm=float(charm),
        original_chi2_cap=problem.config["spectral_smoothing"]["chi2_ceiling"],
        chi2_cap_pass=float(chi) <= problem.config["spectral_smoothing"]["chi2_ceiling"],
    )


def metrics(out):
    return jsonable(
        dict(
            total=out.total_loss,
            positivity=out.positivity_loss,
            monotonicity=out.monotonicity_loss,
            per_positivity=out.per_rapidity_positivity,
            per_monotonicity=out.per_rapidity_monotonicity,
            y=out.rapidities,
            **out.metrics,
        )
    )


def save_evaluation(path, problem, out, n, audit):
    path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path / "state.npz",
        r=problem.r.cpu(),
        k=problem.operator().k.cpu(),
        N0=n.detach().cpu(),
        C2=float(problem.model.c2().detach()),
        y=out.rapidities.cpu(),
        spectrum=out.spectra.detach().cpu(),
        flow_y=out.flow.y.cpu(),
        NrY=out.flow.N.detach().cpu(),
    )
    write(path / "evaluation.json", dict(BK=metrics(out), initial=audit, timing=out.timing))
    torch.save(out.flow.replay.to("cpu"), path / "replay.pt")
    write(path / "replay.json", out.flow.replay.metadata())


def combined_backward(problem, layer, path, weight, prepared=None):
    params = list(problem.net.parameters())
    problem.model.zero_grad(set_to_none=True)
    sync()
    started = time.perf_counter()
    _, original_loss, _, _ = problem.data()
    # Cheap original-objective gradient only. No BK backward is repeated.
    original_grads = torch.autograd.grad(original_loss, params, retain_graph=True)
    g_original = flatten(original_grads).detach()
    if prepared is None:
        n = problem.model(problem.r)
        out = layer(n)
    else:
        out, n = prepared
    n.retain_grad()
    sync()
    forward_end = time.perf_counter()
    print("FORWARD", json.dumps(jsonable(dict(BK=metrics(out), timing=out.timing))), flush=True)
    total = original_loss + weight * out.total_loss
    entered = []

    def at_bk(g):
        sync()
        entered.append(time.perf_counter())
        return g

    hook = out.flow.N.register_hook(at_bk)
    total.backward()  # ONE combined backward, all five targets and original loss.
    sync()
    ended = time.perf_counter()
    hook.remove()
    gradients = flatten([p.grad for p in params]).detach()
    g_bk = (gradients - g_original) / weight
    # Independent diagnostic of BK's actual NN contribution, without subtractive cancellation.
    # Reuses N0 cotangent only through the small network, never the BK adjoint.
    probe_n = problem.model(problem.r)
    g_bk_chain = flatten(
        torch.autograd.grad(probe_n, params, grad_outputs=n.grad / weight)
    ).detach()
    assert torch.isfinite(gradients).all() and torch.isfinite(g_bk_chain).all()
    norms = dict(
        original=float(g_original.norm()),
        BK=float(g_bk_chain.norm()),
        combined=float(gradients.norm()),
        N0_BK=float(n.grad.norm() / weight),
        BK_chain_difference=float((g_bk_chain - g_bk).norm()),
        cosine=float(torch.nn.functional.cosine_similarity(g_original[None], g_bk_chain[None])[0]),
    )
    elapsed = dict(
        out.timing,
        forward_total_s=forward_end - started,
        combined_backward_s=ended - forward_end,
        BK_and_NN_backward_s=ended - entered[0] if entered else 0.0,
        total_s=ended - started,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        BK_backward_entries=len(entered),
    )
    np.savez_compressed(
        path / "gradient.npz",
        original=g_original.cpu(),
        BK=g_bk_chain.cpu(),
        combined=gradients.cpu(),
        N0_BK=(n.grad / weight).cpu(),
        parameter_names=np.asarray([name for name, _ in problem.net.named_parameters()]),
    )
    write(
        path / "backward.json",
        dict(
            original_loss=float(original_loss.detach()),
            BK=metrics(out),
            weight=weight,
            total=float(total.detach()),
            norms=norms,
            timing=elapsed,
        ),
    )
    print(
        "BACKWARD",
        json.dumps(jsonable(dict(norms=norms, timing=elapsed, BK=metrics(out)))),
        flush=True,
    )
    return out, n, g_original, g_bk_chain, elapsed


def updates(args):
    """Continue the calibrated phase4, reusing each accepted candidate's graph."""
    output = Path(args.output)
    status = json.loads((output / "status.json").read_text())
    if status["status"] != "calibrated":
        raise ValueError("Only the immutable calibrated starting point is supported")
    calibration = json.loads((output / "calibration.json").read_text())
    if calibration["weight"] is None:
        write(
            output / "status.json",
            dict(
                status="no_nonzero_BK_gradient",
                updates=0,
                reason="Do not fabricate a violation or force network updates",
            ),
        )
        return
    problem, layer, saved, metadata = setup()
    params = list(problem.net.parameters())
    weight = calibration["weight"]
    # Plain NN optimizer; projection reuses the original training implementation.
    # This is a fresh phase4 optimizer, not an incompatible phase3 LBFGS history.
    optimizer = torch.optim.SGD(params, lr=1.0, momentum=0.9)
    from src.feasible import assign, project_direction, vector

    history = []
    step_norm = args.step_norm
    before = calibration["BK"]
    initial = initial_audit(problem)
    prepared = None
    for index in range(1, args.updates + 1):
        update_path = output / f"update_{index:02d}"
        update_path.mkdir(exist_ok=False)
        torch.cuda.reset_peak_memory_stats()
        out, n, go, gb, timing = combined_backward(problem, layer, update_path, weight, prepared)
        before = metrics(out)
        old_original = float(problem.data()[1].detach())
        predicted_gradient = go + weight * gb
        saved_start = vector(params).clone()
        snapshot = NetworkTransaction(problem.model, optimizer)
        assert torch.isfinite(predicted_gradient).all()
        accepted = False
        # Release only the used graph. Candidate graphs are retained only on acceptance.
        del out, n
        prepared = None
        gc.collect()
        for trial in range(6):
            trial_path = update_path / f"try_{trial:02d}"
            trial_path.mkdir(exist_ok=False)
            snapshot.restore()
            offset = 0
            for p in params:
                p.grad = predicted_gradient[offset : offset + p.numel()].view_as(p).clone()
                offset += p.numel()
            optimizer.step()
            proposed = vector(params) - saved_start
            # Optimizer state includes its actual momentum. Projected line search
            # changes the primal displacement; no gradient clipping is applied.
            proposed *= step_norm / max(float(proposed.norm()), step_norm)
            assign(params, saved_start)
            projection_start = time.perf_counter()
            projected, active = project_direction(
                params,
                proposed,
                lambda: problem.spectrum_projection_constraints(3),
                active_margin=0.1,
                inward_bias=0.02,
                solver="reduced_qp",
            )
            projected *= min(1.0, step_norm / max(float(projected.norm()), 1e-30))
            assign(params, saved_start + projected)
            sync()
            audit_start = time.perf_counter()
            audit = initial_audit(problem)
            elapsed_audit = time.perf_counter() - audit_start
            np.savez_compressed(
                trial_path / "candidate.npz",
                N0=problem.model(problem.r).detach().cpu(),
                parameter_delta=projected.cpu(),
            )
            record = dict(
                step_norm_limit=step_norm,
                actual_parameter_step_norm=float(projected.norm()),
                predicted_BK_decrease=-float(gb @ projected),
                predicted_weighted_BK_decrease=-float(weight * gb @ projected),
                predicted_original_decrease=-float(go @ projected),
                predicted_combined_decrease=-float(predicted_gradient @ projected),
                initial=audit,
                active_rows=active,
                projection_s=audit_start - projection_start,
                initial_audit_s=elapsed_audit,
            )
            if not audit["passed"] or not audit["chi2_cap_pass"]:
                record.update(status="rejected_initial", reasons=["initial_constraints"])
                write(trial_path / "decision.json", record)
                snapshot.restore()
                print("REJECT_INITIAL", index, trial, audit["residual_max"], flush=True)
                step_norm *= 0.5
                continue
            candidate_n = problem.model(problem.r)
            # Only candidates passing cheap initial guards reach a real BK run.
            candidate_out = layer(candidate_n)
            after = metrics(candidate_out)
            reasons = rejection_reasons(
                before, after, audit, old_original, audit["original_loss"], weight
            )
            record.update(
                before=before,
                after=after,
                original_before=old_original,
                original_after=audit["original_loss"],
                weight=weight,
                actual_BK_decrease=before["total"] - after["total"],
                actual_combined_decrease=(
                    old_original
                    + weight * before["total"]
                    - audit["original_loss"]
                    - weight * after["total"]
                ),
                timing=candidate_out.timing,
                reasons=reasons,
                status="accepted_experimental" if not reasons else "rejected_dynamic",
            )
            write(trial_path / "decision.json", record)
            save_evaluation(trial_path, problem, candidate_out, candidate_n, audit)
            print("CANDIDATE", index, trial, json.dumps(jsonable(record)), flush=True)
            if reasons:
                del candidate_out, candidate_n
                snapshot.restore()
                gc.collect()
                step_norm *= 0.5
                continue
            accepted = True
            prepared = candidate_out, candidate_n
            before, initial = after, audit
            checkpoint = dict(
                format="positive_adaptive_gamma_inverse_v1",
                config=saved["config"],
                phase=4,
                iteration=index,
                model_state=copy.deepcopy(problem.model.state_dict()),
                optimizer_state=copy.deepcopy(optimizer.state_dict()),
                source=metadata,
                row=dict(chi2=audit["original_loss"], BK=after, initial=audit),
                experimental=True,
                weight=weight,
                step_norm=step_norm,
            )
            torch.save(checkpoint, trial_path / "accepted.pt")
            torch.save(checkpoint, output / "last.pt")
            history.append(dict(update=index, candidate=str(trial_path), **record))
            write(output / "history.json", history)
            write(
                output / "status.json",
                dict(
                    status="running",
                    updates=len(history),
                    last=str(trial_path),
                    weight=weight,
                    BK=before,
                ),
            )
            break
        if not accepted:
            snapshot.restore()
            write(
                output / "status.json",
                dict(
                    status="stopped_no_accepted_direction",
                    updates=len(history),
                    weight=weight,
                    BK=before,
                ),
            )
            break
    # Exactly one high-budget forward, on the final accepted network only.
    if history:
        if prepared is not None:
            del prepared
        gc.collect()
        torch.cuda.empty_cache()
        final_path = output / "final_500000_seed7"
        final_path.mkdir(exist_ok=False)
        layer.bk_config = replace(layer.bk_config, MCINTPOINTS=500000)
        with torch.no_grad():
            final_n = problem.model(problem.r)
            final_out = layer(final_n)
        save_evaluation(final_path, problem, final_out, final_n, initial)
        write(
            output / "status.json",
            dict(
                status="complete_experimental",
                updates=len(history),
                last=history[-1]["candidate"],
                weight=weight,
                BK=before,
                final_500000=metrics(final_out),
            ),
        )


def run(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "input_provenance.json").exists():
        raise FileExistsError(
            "Calibration exists: use --continue-updates, or a new --output for a separate run"
        )
    shutil.copy2(__file__, output / "phase4_network_finetuning.py")
    problem, layer, saved, metadata = setup()
    write(output / "input_provenance.json", metadata)
    shutil.copy2(SOURCE / "last.pt", output / "source_phase3.pt")
    audit = initial_audit(problem)
    write(output / "source_initial_audit.json", audit)
    assert audit["passed"] and audit["chi2_cap_pass"]
    print("SOURCE", json.dumps(jsonable(dict(metadata=metadata, audit=audit))), flush=True)
    path = output / "baseline"
    path.mkdir(exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    out, n, g_original, g_bk, elapsed = combined_backward(problem, layer, path, 1.0)
    save_evaluation(path, problem, out, n, audit)
    weight = float(g_original.norm() / g_bk.norm()) if g_bk.norm() > 0 else None
    write(
        output / "calibration.json",
        dict(
            weight=weight,
            rule="Equal unprojected network gradient L2 norms",
            original_loss=audit["original_loss"],
            BK=metrics(out),
            original_gradient_norm=float(g_original.norm()),
            BK_gradient_norm=float(g_bk.norm()),
        ),
    )
    torch.save(
        dict(
            format="experimental_phase4_network_v1",
            phase=4,
            iteration=0,
            config=saved["config"],
            model_state=problem.model.state_dict(),
            source=metadata,
            BK=metrics(out),
            audit=audit,
        ),
        output / "baseline.pt",
    )
    write(
        output / "status.json", dict(status="calibrated", updates=0, weight=weight, BK=metrics(out))
    )
    print("CALIBRATED", weight, flush=True)


def final_gradient(args):
    """One terminal 100k gradient record, without another optimizer update.

    It is separate from the single requested 500k forward validation. The
    archived 500k source trajectory is transformed only at the five targets;
    no additional BK evolution or HERA calculation is performed for it.
    """
    output = Path(args.output)
    status = json.loads((output / "status.json").read_text())
    if status["status"] != "complete_experimental":
        raise ValueError("Finish the phase4 updates and final forward first")
    path = output / "final_gradient_100000"
    path.mkdir(exist_ok=False)
    problem, layer, _, _ = setup()
    saved = torch.load(output / "last.pt", weights_only=False, map_location="cpu")
    problem.model.load_state_dict(saved["model_state"], strict=True)
    parameters_before = flatten([p.detach().clone() for p in problem.net.parameters()])
    audit = initial_audit(problem)
    from src.validation import validate_structure

    full_structure = validate_structure(
        problem.net,
        problem.config["evaluation"]["radial_points"],
        gamma_cap=problem.config["physics"]["gamma_max"],
    )
    write(path / "final_full_structure.json", full_structure)
    assert full_structure["passed"] and full_structure["gamma_conditions_pass"]
    torch.cuda.reset_peak_memory_stats()
    out, n, _, _, _ = combined_backward(problem, layer, path, saved["weight"])
    save_evaluation(path, problem, out, n, audit)
    assert torch.equal(parameters_before, flatten([p.detach() for p in problem.net.parameters()]))
    expected = status["BK"]
    actual = metrics(out)
    write(
        path / "consistency.json",
        dict(
            optimizer_steps=0,
            before=expected,
            repeated=actual,
            loss_difference=actual["total"] - expected["total"],
        ),
    )
    del out, n
    gc.collect()

    archive = SOURCE / "bk_evolution_k1fin_corrected/evolution.npz"
    with np.load(archive) as a:
        assert np.array_equal(a["r"], problem.r.cpu())
        indices = [int(np.argmin(abs(a["y"] - y))) for y in layer.targets]
        assert np.max(abs(a["y"][indices] - np.asarray(layer.targets))) < 1e-12
        states = torch.from_numpy(a["N"][indices].copy()).cuda()
        with np.load(output / "baseline/state.npz") as source:
            source_error = float(np.max(abs(a["N"][0] - source["N0"])))
        assert source_error < 1e-14
        c2 = float(a["C2"])
    assert c2 == layer.bk_config.C2
    from nlo_torch.numerics.momentum_differentiable import fourier_bessel_differentiable
    from nlo_torch.spectral_refiner.objectives import focused, residuals

    with torch.no_grad():
        spectra = fourier_bessel_differentiable(
            problem.r[:-1], states[:, :-1], layer.k, plan=layer.plan
        )
        pos, mono = residuals(spectra, layer.k)
        pp, pm = torch.stack([focused(v) for v in pos]), torch.stack([focused(v) for v in mono])
        reference = dict(
            positivity=pp.sum() + pp.max(),
            monotonicity=pm.sum() + pm.max(),
            negative_count=(spectra < 0).sum(-1),
            floor_violations=(pos > 0).sum(-1),
            strict_violations=(mono > 0).sum(-1),
            rising_intervals=(spectra.diff(dim=-1) > 0).sum(-1),
            flat_intervals=(spectra.diff(dim=-1) == 0).sum(-1),
            positivity_max=pos.relu().amax(-1),
            monotonicity_max=mono.relu().amax(-1),
            minimum=spectra.amin(-1),
            per_positivity=pp,
            per_monotonicity=pm,
            y=list(layer.targets),
        )
        reference["total"] = reference["positivity"] + reference["monotonicity"]
    np.savez_compressed(
        output / "archived_before_500000_seed7.npz",
        r=problem.r.cpu(),
        k=layer.k.cpu(),
        y=layer.targets,
        NrY=states.cpu(),
        spectrum=spectra.cpu(),
    )
    write(
        output / "archived_before_500000_seed7.json",
        dict(
            archive=str(archive),
            sha256=sha(archive),
            source_checkpoint_sha256=sha(SOURCE / "last.pt"),
            config=str(SOURCE / "bk_evolution_k1fin_corrected/run_config.json"),
            samples=500000,
            seed=7,
            C2=c2,
            initial_max_error=source_error,
            archived_production_trajectory=True,
            recomputed_with_current_formal_Filon=True,
            caveat="Archived production solver revision differs; not a fresh paired forward test.",
            BK=reference,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--continue-updates", action="store_true")
    parser.add_argument("--final-gradient", action="store_true")
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--step-norm", type=float, default=0.001)
    args = parser.parse_args()
    try:
        if args.continue_updates and args.final_gradient:
            raise ValueError("Select one operation")
        if args.final_gradient:
            final_gradient(args)
        elif args.continue_updates:
            updates(args)
        else:
            run(args)
    except Exception:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "failure.txt").write_text(traceback.format_exc())
        raise
