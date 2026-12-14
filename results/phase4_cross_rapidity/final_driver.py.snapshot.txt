"""Continue phase4's actual NN with an experimental Y2/Y4 ordering objective.

Only existing stored spectra are used for preflight. Each new loss evaluation
has one Y10 BK forward and one combined backward; accepted graphs are reused.
"""

import argparse
import copy
import gc
import json
import shutil
import time
import traceback
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import phase4_network_finetuning as old
import torch
from scipy.signal import find_peaks

from nlo_torch.spectral_refiner import BKSpectralLossResult, CrossRapiditySpectralLoss

SOURCE = old.OUTPUT
OUTPUT = SOURCE.parent / "phase4_cross_rapidity"
WINDOW = (2.0, 11.0)


def groups(k, mask):
    ids = np.flatnonzero(mask)
    split = np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1)
    return [
        dict(k_min=float(k[g[0]]), k_max=float(k[g[-1]]), points=len(g)) for g in split if len(g)
    ]


def pair_analysis(k, s, *, error=None):
    """Array diagnostics only; 10% contact/prominence are not physical thresholds."""
    difference = s[1] - s[0]
    roots = []
    for i in np.flatnonzero(np.signbit(difference[:-1]) != np.signbit(difference[1:])):
        f = -difference[i] / (difference[i + 1] - difference[i])
        estimate = np.exp(np.log(k[i]) + f * np.log(k[i + 1] / k[i]))
        roots.append(
            dict(bracket=[float(k[i]), float(k[i + 1])], log_linear_estimate=float(estimate))
        )
    window = (k >= WINDOW[0]) & (k <= WINDOW[1])
    # A budget discrepancy is an empirical reliability diagnostic, not an error proof.
    reliable = np.isfinite(s[:2]).all(0) & (s[:2] > 1e-12).all(0)
    if error is not None:
        reliable &= (s[:2] > 3 * error[:2] + 1e-12).all(0)
    ratio = np.divide(s[1, reliable], s[0, reliable])
    contact = np.zeros(len(k), dtype=bool)
    contact[reliable] = abs(ratio - 1) <= 0.1
    ratio_extrema = []
    valid = reliable & window
    ids = np.flatnonzero(valid)
    if len(ids):
        z = s[1, ids] / s[0, ids]
        for sign, name in [(1, "local_maximum"), (-1, "local_minimum")]:
            peaks, _ = find_peaks(sign * z, prominence=0.01)
            ratio_extrema += [dict(kind=name, k=float(k[ids[j]]), ratio=float(z[j])) for j in peaks]
    shoulders = []
    if bool(reliable[window].all()):
        ids = np.flatnonzero(window)
        for row, y in [(0, 2), (1, 4)]:
            slope = np.gradient(np.log(s[row, ids]), np.log(k[ids]))
            peaks, _ = find_peaks(slope, prominence=0.1)
            shoulders += [dict(y=y, k=float(k[ids[j]]), log_slope=float(slope[j])) for j in peaks]
    return dict(
        crossings=roots,
        inverse_intervals=groups(k, (difference < 0) & window),
        contact_regions_10percent=groups(k, contact & window),
        ratio_extrema=ratio_extrema,
        shoulder_log_slope_maxima=shoulders,
        minimum_ratio_in_window=float((s[1, valid] / s[0, valid]).min()) if valid.any() else None,
        reliable_ratio_points_in_window=int(valid.sum()),
        diagnostic_only=dict(
            contact_relative_gap=0.1,
            ratio_prominence=0.01,
            slope_prominence=0.1,
            budget_error_factor=3,
        ),
    )


def preflight(output):
    files = dict(
        phase3_100000=SOURCE / "baseline/state.npz",
        phase3_500000=SOURCE / "archived_before_500000_seed7.npz",
        phase4_100000=SOURCE / "final_gradient_100000/state.npz",
        phase4_500000=SOURCE / "final_500000_seed7/state.npz",
    )
    arrays = {name: dict(np.load(path)) for name, path in files.items()}
    k = arrays["phase4_100000"]["k"]
    evidence = {}
    for name, a in arrays.items():
        assert np.array_equal(a["k"], k) and a["spectrum"].shape == (5, 8002)
        phase = name.split("_")[0]
        error = abs(arrays[phase + "_100000"]["spectrum"] - arrays[phase + "_500000"]["spectrum"])
        s = a["spectrum"]
        loss = CrossRapiditySpectralLoss(torch.from_numpy(k))(
            torch.from_numpy(s), torch.tensor([2.0, 4.0, 6.0, 8.0, 10.0], dtype=torch.float64)
        )
        evidence[name] = dict(
            path=str(files[name]),
            sha256=old.sha(files[name]),
            analysis=pair_analysis(k, s, error=error),
            cross=old.jsonable(loss.metrics),
        )
    base = json.loads((SOURCE / "final_gradient_100000/evaluation.json").read_text())["BK"]["total"]
    cross = evidence["phase4_100000"]["cross"]["loss"]
    beta = 0.25 * base / cross
    selection = dict(
        window=WINDOW,
        margin=0.0,
        experimental=True,
        beta=beta,
        weight_rule="Initial weighted cross loss = 25% of retained primary BK loss",
        evidence=evidence,
        reason="Stable intermediate inversion ends at 10.86 GeV; ceil -> 11. "
        "Lower edge 2 GeV follows the requested shoulder region. "
        "Normal low-k crossing near 0.289 and high-k asymptote are excluded.",
        limitations="Two existing MC budgets; no new BK, Gauss or multiprecision run. "
        "Phase3 500k reference uses older production solver revision.",
    )
    old.write(output / "window_selection.json", selection)
    return selection


@dataclass
class JointResult(BKSpectralLossResult):
    primary_loss: torch.Tensor
    cross: object


class JointLoss(torch.nn.Module):
    def __init__(self, layer, beta):
        super().__init__()
        self.bk = layer
        self.ordering = CrossRapiditySpectralLoss(layer.k, window=WINDOW)
        self.beta = beta
        self.forward_calls = 0

    def forward(self, n):
        self.forward_calls += 1
        out = self.bk(n)
        start = time.perf_counter()
        cross = self.ordering(out.spectra, out.rapidities)
        old.sync()
        values = {f.name: getattr(out, f.name) for f in fields(out)}
        values["total_loss"] = out.total_loss + self.beta * cross.loss
        values["timing"] = dict(out.timing, cross_loss_s=time.perf_counter() - start)
        return JointResult(**values, primary_loss=out.total_loss, cross=cross)


def primary_metrics(out):
    values = old.metrics(out)
    values["total"] = float(out.primary_loss.detach())
    return values


def record_objectives(out, beta):
    return dict(
        primary=primary_metrics(out),
        cross=old.jsonable(out.cross.metrics),
        cross_weight=beta,
        joint_spectral_loss=float(out.total_loss.detach()),
    )


def save_state(path, problem, out, n, audit, beta, *, save_replay=True):
    if save_replay:
        old.save_evaluation(path, problem, out, n, audit)
    summary = record_objectives(out, beta)
    s = out.spectra.detach().cpu().numpy()
    k = problem.operator().k.cpu().numpy()
    summary["pair_analysis"] = pair_analysis(k, s)
    old.write(path / "objectives.json", summary)
    reliable = np.isfinite(s[:2]).all(0) & (s[:2] > 1e-12).all(0)
    np.savez_compressed(
        path / "cross_spectrum.npz",
        k=k,
        difference=s[1] - s[0],
        normalized_difference=out.cross.normalized_difference.detach().cpu(),
        window_mask=out.cross.residual.new_tensor(
            (k >= WINDOW[0]) & (k <= WINDOW[1]), dtype=torch.bool
        ).cpu(),
        ratio_k=k[reliable],
        ratio=s[1, reliable] / s[0, reliable],
    )
    return summary


def reasons(before, after, audit, old_chi, new_chi, weight):
    # The NEW joint score supersedes the previous two-term aggregate score.
    # Retain every physical guard, original loss CAP, and primary protection.
    result = [
        r
        for r in old.rejection_reasons(
            before["primary"], after["primary"], audit, old_chi, new_chi, weight
        )
        if r != "combined_loss_not_decreased"
    ]
    if not after["cross"]["loss"] < before["cross"]["loss"]:
        result.append("experimental_cross_loss_not_decreased")
    for key in ["violations", "maximum_violation"]:
        if after["cross"][key] > before["cross"][key]:
            result.append("experimental_cross_" + key + "_increased")
    if not new_chi + weight * after["joint_spectral_loss"] < (
        old_chi + weight * before["joint_spectral_loss"]
    ):
        result.append("joint_score_not_decreased")
    return result


def adopt_evaluated_candidate(output, candidate, problem, optimizer, params, joint, weight):
    """Reclassify a stored trial under the new joint score; never rerun its BK.

    The old rejection is kept byte-for-byte. Reconstruct the network and SGD
    momentum from its exact parent, saved gradient and projected displacement.
    """
    from src.feasible import assign, vector

    candidate = candidate.resolve()
    candidate.relative_to(output.resolve())
    decision = json.loads((candidate / "decision.json").read_text())
    if decision["status"] != "rejected_dynamic" or decision["reasons"] != [
        "combined_loss_not_decreased"
    ]:
        raise ValueError("Only the obsolete-aggregate-only rejection can be reused")
    if reasons(
        decision["before"],
        decision["after"],
        decision["initial"],
        decision["original_before"],
        decision["original_after"],
        weight,
    ):
        raise ValueError("Stored candidate fails the new joint criterion")
    assert decision["before"]["cross_weight"] == joint.beta
    parent = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
    problem.model.load_state_dict(parent["model_state"], strict=True)
    optimizer.load_state_dict(parent["optimizer_state"])
    with np.load(candidate.parent / "state.npz") as a:
        assert torch.equal(problem.model(problem.r).detach().cpu(), torch.from_numpy(a["N0"]))
    origin = vector(params).clone()
    g = np.load(candidate.parent / "gradient.npz")["combined"]
    offset = 0
    optimizer.zero_grad(set_to_none=True)
    for p in params:
        p.grad = torch.from_numpy(g[offset : offset + p.numel()].copy()).to(p).view_as(p)
        offset += p.numel()
    optimizer.step()
    with np.load(candidate / "candidate.npz") as a:
        displacement = torch.from_numpy(a["parameter_delta"].copy()).to(origin)
        expected_n = torch.from_numpy(a["N0"].copy())
    assign(params, origin + displacement)
    assert torch.equal(problem.model(problem.r).detach().cpu(), expected_n)
    audit = old.initial_audit(problem)
    assert audit["passed"] and audit["chi2_cap_pass"]
    assert abs(audit["original_loss"] - decision["original_after"]) < 1e-13
    adopted = dict(
        decision,
        status="accepted_experimental",
        reasons=[],
        original_rejection_record=str(candidate / "decision.json"),
        old_rejection_preserved=True,
        no_BK_rerun=True,
        optimizer_reconstruction="Exact parent SGD state + saved combined gradient",
        acceptance_policy="New joint score + primary protections + original hard cap",
    )
    dest = output / "adopted_update_02"
    dest.mkdir(exist_ok=False)
    old.write(dest / "decision.json", adopted)
    parent.update(
        model_state=copy.deepcopy(problem.model.state_dict()),
        optimizer_state=copy.deepcopy(optimizer.state_dict()),
        iteration=parent["iteration"] + 1,
        continuation_update=2,
        row=dict(chi2=audit["original_loss"], objectives=decision["after"], initial=audit),
        step_norm=decision["step_norm_limit"],
    )
    torch.save(parent, dest / "accepted.pt")
    torch.save(parent, output / "last.pt")
    history = json.loads((output / "history.json").read_text())
    assert len(history) == 1
    history.append(dict(update=2, path=str(candidate), **adopted))
    old.write(output / "history.json", history)
    old.write(
        output / "policy_correction.json",
        dict(
            explanation="New cross term requires the new joint score. The old two-term aggregate "
            "is superseded; no physical constraint or original loss cap is relaxed.",
            adopted_trial=str(candidate),
            old_rejections_retained=True,
            interrupted_attempt=str(output / "update_02/try_03"),
            source_checkpoint=old.sha(SOURCE / "final.pt"),
        ),
    )
    print("ADOPT_STORED_CANDIDATE", candidate, audit["original_loss"], flush=True)
    return history, parent["step_norm"]


def run(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if args.resume_candidate and args.resume_saved_gradient:
        raise ValueError("Select one recovery method")
    resuming = args.resume_candidate is not None or args.resume_saved_gradient is not None
    if (output / "input_provenance.json").exists() and not resuming:
        raise FileExistsError("Do not overwrite an existing continuation")
    selection = (
        json.loads((output / "window_selection.json").read_text())
        if resuming
        else preflight(output)
    )
    problem, layer, _, metadata = old.setup()
    source = torch.load(SOURCE / "final.pt", map_location="cpu", weights_only=False)
    problem.model.load_state_dict(source["model_state"], strict=True)
    assert float(problem.model.c2().detach()) == 0.6793682990014769
    assert float(problem.model.sigma0().detach()) == 80.0000004
    with torch.no_grad():
        assert torch.equal(problem.model(problem.r).cpu(), source["N0"])
    params = list(problem.net.parameters())
    assert sum(p.numel() for p in params) == 15914
    optimizer = torch.optim.SGD(params, lr=1.0, momentum=0.9)
    optimizer.load_state_dict(source["optimizer_state"])
    joint = JointLoss(layer, selection["beta"])
    weight = source["weight"]
    step_limit = source["step_norm"]
    metadata["phase3_template_iteration"] = metadata["checkpoint_iteration"]
    metadata.update(
        source=str(SOURCE / "final.pt"),
        checkpoint_sha256=old.sha(SOURCE / "final.pt"),
        solver_commit="cb6bf1a",
        experiment="experimental_cross_rapidity_continuation",
        original_phase4_iteration=source["iteration"],
        checkpoint_iteration=source["iteration"],
        source_NC=source["row"]["initial"]["NC"],
        source_charm=source["row"]["initial"]["charm"],
        source_N0_matches_checkpoint_exactly=True,
        retained_primary_weight=weight,
        cross_weight=joint.beta,
        cross_window=WINDOW,
        cross_margin=0.0,
        optimizer_state_restored=True,
        acceptance_policy="New joint score + primary protections + original hard cap",
    )
    if resuming:
        original = json.loads((output / "input_provenance.json").read_text())
        backup = output / (
            "pre_reweight_provenance.json"
            if args.resume_saved_gradient
            else "initial_driver_provenance.json"
        )
        if backup.exists():
            raise FileExistsError("Recovery provenance already exists; do not overwrite it")
        old.write(backup, original)
    old.write(output / "input_provenance.json", metadata)
    snapshot = (
        "reweighted_driver.py"
        if args.resume_saved_gradient
        else "resume_driver.py"
        if resuming
        else "executed_driver.py"
    )
    shutil.copy2(__file__, output / snapshot)
    from src.feasible import assign, project_direction, vector

    prepared = None
    cached_gradient = None
    history = []
    if args.resume_candidate:
        history, step_limit = adopt_evaluated_candidate(
            output, args.resume_candidate, problem, optimizer, params, joint, weight
        )
        # Five completed joint forwards and one interrupted trial in the initial run.
        # Counters include the interruption, not an extra component-wise evolution.
        joint.forward_calls = 6
        checkpoint = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
    elif args.resume_saved_gradient:
        checkpoint = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
        problem.model.load_state_dict(checkpoint["model_state"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        history = json.loads((output / "history.json").read_text())
        folder = args.resume_saved_gradient.resolve()
        folder.relative_to(output.resolve())
        with np.load(folder / "state.npz") as a:
            assert torch.equal(problem.model(problem.r).detach().cpu(), torch.from_numpy(a["N0"]))
        with np.load(folder / "gradient.npz") as a:
            go = torch.from_numpy(a["original"].copy()).to(params[0])
            gs = torch.from_numpy(a["BK"].copy()).to(params[0])
            old_combined = torch.from_numpy(a["combined"].copy()).to(params[0])
        measured = json.loads((folder / "backward.json").read_text())
        if not bool(torch.isfinite(go).all() and torch.isfinite(gs).all() and gs.norm() > 0):
            raise ValueError("A finite nonzero saved spectral VJP is required for reweighting")
        prior_weight = measured["weight"]
        linear_error = float((go + prior_weight * gs - old_combined).abs().max())
        assert torch.allclose(go + prior_weight * gs, old_combined, rtol=1e-12, atol=1e-12)
        # A step-local, detached loss coefficient; no derivative through this choice.
        weight = max(prior_weight, 1.1 * float(go.norm() / gs.norm()))
        cached_gradient = go + weight * gs
        step_limit = checkpoint["step_norm"]
        metadata.update(
            active_spectral_weight=weight,
            original_spectral_weight=prior_weight,
            spectral_gradient_rebalanced=True,
        )
        old.write(output / "reweighted_provenance.json", metadata)
        old.write(
            output / "weight_rebalance.json",
            dict(
                previous_weight=prior_weight,
                active_weight=weight,
                original_gradient_norm=float(go.norm()),
                spectral_gradient_norm=float(gs.norm()),
                rule="Weighted spectral parameter gradient norm = 1.1 * original gradient norm",
                fixed_during_step=True,
                derivative_through_weight=False,
                saved_combined_gradient_linearity_max_error=linear_error,
                source_backward=str(folder / "backward.json"),
                additional_BK_backward=0,
                additional_BK_forward_for_reweighting=0,
                formula="g_used = g_original + active_weight * g_spectral",
            ),
        )
        records = list(output.glob("update_*/try_*/decision.json"))
        latest = max(f.stat().st_mtime for f in records)
        counter = max(json.loads(f.read_text()).get("BK_forwards_so_far", 0) for f in records)
        unfinished = [
            f
            for f in output.glob("update_*/try_*/candidate.npz")
            if not (f.parent / "decision.json").exists() and f.stat().st_mtime > latest
        ]
        joint.forward_calls = counter + len(unfinished)
    for update in range(len(history) + 1, args.updates + 1):
        started = time.perf_counter()
        path = output / (
            f"reweighted_update_{update:02d}"
            if cached_gradient is not None
            else f"update_{update:02d}"
        )
        path.mkdir(exist_ok=False)
        audit = old.initial_audit(problem)
        assert audit["passed"] and audit["chi2_cap_pass"]
        old_chi = audit["original_loss"]
        torch.cuda.reset_peak_memory_stats()
        # Reuse unchanged phase4 combined-backward implementation. Its BK gradient
        # field now denotes primary+beta*cross, not an isolated component VJP.
        if cached_gradient is None:
            out, n, _, _, timing = old.combined_backward(
                problem, joint, path, weight, prepared=prepared
            )
            before = save_state(path, problem, out, n, audit, joint.beta)
            grad = old.flatten([p.grad for p in params]).detach().clone()
            del out, n
        else:
            before = json.loads((args.resume_saved_gradient / "objectives.json").read_text())
            grad = cached_gradient
            for name in ["state.npz", "cross_spectrum.npz", "objectives.json"]:
                shutil.copy2(args.resume_saved_gradient / name, path / name)
            with np.load(args.resume_saved_gradient / "gradient.npz") as a:
                values = {k: a[k] for k in a.files}
            values["combined"] = grad.cpu().numpy()
            np.savez_compressed(path / "gradient.npz", **values)
            old.write(
                path / "backward_reuse.json",
                dict(
                    source=str(args.resume_saved_gradient),
                    BK_forward_calls=0,
                    BK_backward_calls=0,
                    weight=weight,
                    network_gradient_norm=float(grad.norm()),
                    source_contains_one_actual_combined_BK_backward=True,
                ),
            )
            print("REUSE_ACTUAL_VJP", weight, float(grad.norm()), flush=True)
            cached_gradient = None
        assert torch.isfinite(grad).all()
        snapshot = old.NetworkTransaction(problem.model, optimizer)
        start_parameters = vector(params).clone()
        prepared = None
        gc.collect()
        accepted = False
        for trial in range(6):
            trial_path = path / f"try_{trial:02d}"
            trial_path.mkdir(exist_ok=False)
            snapshot.restore()
            offset = 0
            for p in params:
                p.grad = grad[offset : offset + p.numel()].view_as(p).clone()
                offset += p.numel()
            optimizer.step()
            proposed = vector(params) - start_parameters
            proposed *= min(1.0, step_limit / max(float(proposed.norm()), 1e-30))
            assign(params, start_parameters)
            projected, active = project_direction(
                params,
                proposed,
                lambda: problem.spectrum_projection_constraints(3),
                active_margin=0.1,
                inward_bias=0.02,
                solver="reduced_qp",
            )
            projected *= min(1.0, step_limit / max(float(projected.norm()), 1e-30))
            assign(params, start_parameters + projected)
            candidate_audit = old.initial_audit(problem)
            candidate_n = problem.model(problem.r)
            np.savez_compressed(
                trial_path / "candidate.npz",
                N0=candidate_n.detach().cpu(),
                parameter_delta=projected.cpu(),
            )
            decision = dict(
                initial=candidate_audit,
                step_norm_limit=step_limit,
                step_norm_actual=float(projected.norm()),
                active_initial_rows=active,
                predicted_joint_score_decrease=-float(grad @ projected),
            )
            if not candidate_audit["passed"] or not candidate_audit["chi2_cap_pass"]:
                decision.update(status="rejected_initial", reasons=["initial_hard_conditions"])
                old.write(trial_path / "decision.json", decision)
                snapshot.restore()
                step_limit *= 0.5
                del candidate_n
                print("REJECT_INITIAL", update, trial, flush=True)
                continue
            candidate_out = joint(candidate_n)
            after = save_state(
                trial_path, problem, candidate_out, candidate_n, candidate_audit, joint.beta
            )
            reject = reasons(
                before, after, candidate_audit, old_chi, candidate_audit["original_loss"], weight
            )
            decision.update(
                before=before,
                after=after,
                reasons=reject,
                original_before=old_chi,
                original_after=candidate_audit["original_loss"],
                actual_joint_score_decrease=(
                    old_chi
                    + weight * before["joint_spectral_loss"]
                    - candidate_audit["original_loss"]
                    - weight * after["joint_spectral_loss"]
                ),
                status="rejected_dynamic" if reject else "accepted_experimental",
                elapsed_update_s=time.perf_counter() - started,
                BK_forwards_so_far=joint.forward_calls,
                timing=candidate_out.timing,
            )
            old.write(trial_path / "decision.json", decision)
            print("CANDIDATE", update, trial, json.dumps(old.jsonable(decision)), flush=True)
            if reject:
                snapshot.restore()
                del candidate_out, candidate_n
                gc.collect()
                step_limit *= 0.5
                continue
            accepted = True
            prepared = candidate_out, candidate_n
            checkpoint = dict(
                format=source["format"],
                phase=4,
                iteration=source["iteration"] + update,
                continuation_update=update,
                config=source["config"],
                model_state=copy.deepcopy(problem.model.state_dict()),
                optimizer_state=copy.deepcopy(optimizer.state_dict()),
                row=dict(
                    chi2=candidate_audit["original_loss"], objectives=after, initial=candidate_audit
                ),
                source=metadata,
                weight=weight,
                cross_weight=joint.beta,
                step_norm=step_limit,
                experimental=True,
                historical_gradient_acceptance="unpassed_unchanged",
            )
            torch.save(checkpoint, trial_path / "accepted.pt")
            torch.save(checkpoint, output / "last.pt")
            history.append(dict(update=update, path=str(trial_path), **decision))
            old.write(output / "history.json", history)
            old.write(
                output / "status.json",
                dict(status="running", updates=len(history), objectives=after),
            )
            del candidate_out, candidate_n
            break
        if not accepted:
            snapshot.restore()
            old.write(
                output / "status.json",
                dict(
                    status="stopped_no_effective_direction", updates=len(history), objectives=before
                ),
            )
            break
    if history:
        del prepared
        gc.collect()
        torch.cuda.empty_cache()
        # One final high-budget forward only. No additional calibration/terminal evolution.
        final_path = output / "final_500000_seed7"
        final_path.mkdir(exist_ok=False)
        joint.bk.bk_config = replace(joint.bk.bk_config, MCINTPOINTS=500000)
        with torch.no_grad():
            n = problem.model(problem.r)
            out = joint(n)
        audit = old.initial_audit(problem)
        final = save_state(final_path, problem, out, n, audit, joint.beta)
        from src.validation import validate_structure

        structure = validate_structure(
            problem.net,
            source["config"]["evaluation"]["radial_points"],
            gamma_cap=source["config"]["physics"]["gamma_max"],
        )
        old.write(output / "final_full_structure.json", structure)
        assert structure["passed"] and structure["gamma_conditions_pass"]
        for key in ["raw_c2", "raw_sigma0", "c2_range", "sigma0_range"]:
            assert torch.equal(problem.model.state_dict()[key].cpu(), source["model_state"][key])
        checkpoint.update(
            final_500000=final,
            full_structure=structure,
            N0=n.detach().cpu(),
            r=problem.r.cpu(),
            k=layer.k.cpu(),
            primary_targets=layer.targets,
        )
        torch.save(checkpoint, output / "final.pt")
        old.write(
            output / "status.json",
            dict(
                status="complete_experimental",
                updates=len(history),
                BK_forward_calls=joint.forward_calls,
                primary_100000=history[-1]["after"],
                final_500000=final,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--resume-candidate", type=Path)
    parser.add_argument("--resume-saved-gradient", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        preflight(args.output) if args.preflight_only else run(args)
    except Exception:
        (args.output / "failure.txt").write_text(traceback.format_exc())
        raise
