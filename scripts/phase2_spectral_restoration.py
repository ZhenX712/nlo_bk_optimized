"""Experimental six-rapidity restoration from the actual phase2 neural state.

All native BK, CUDA VJP, Filon, gamma architecture and original source files
are reused. Source phase2 hard guards are distinguished from new restoration
targets; no unpassed phase3 log-concavity certificate is assumed.
"""

import argparse
import copy
import gc
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import phase4_network_finetuning as old
import phase4_y0_ordering as ordering
import torch
from phase4_joint_scalars import PhysicalLogModel, scalar_values

from nlo_torch.spectral_refiner import (
    CrossRapiditySpectralLoss,
    DifferentiableBKSpectralLoss,
)
from nlo_torch.spectral_refiner.objectives import (
    focused,
    residuals,
    restoration_terms,
    slope_anomaly,
)

SOURCE = old.SOURCE.parent / "phase2"
OUTPUT = SOURCE.parent / "phase4_from_phase2"
Y = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)
PAIRS = ((0, 2), (2, 4), (0, 4))
AUDIT_PAIRS = PAIRS + ((0, 6), (0, 8), (0, 10))
CAP = 2.2999


def constraint_config():
    return dict(
        target_rapidities=Y,
        positive_floor=1e-12,
        strict_margin=1e-4,
        ordering_pairs=PAIRS,
        ordering_window=[2.0, 11.0],
        ordering_margin=0.0,
        extra_phase3_curvature_required=False,
        original_loss_cap=CAP,
        smoothness=dict(
            definition="existing local log-slope anomaly",
            training_support_points=0,
            certificate_available=False,
            status="pending certification",
        ),
    )


class SixRapidityLoss(torch.nn.Module):
    """One BK flow; six original residuals and the three requested sorting terms."""

    def __init__(self, bk, problem):
        super().__init__()
        self.bk = bk
        object.__setattr__(self, "problem", problem)
        self.orders = torch.nn.ModuleDict(
            {
                ordering.key(p): CrossRapiditySpectralLoss(
                    bk.k, rapidities=p, mean_square_weight=1.0
                )
                for p in AUDIT_PAIRS
            }
        )
        self.calibration = None
        self.forward_calls = 0
        self.smooth_certificate = None
        self.last_smoothness_loss = None

    def configure_smoothness(self, evidence):
        """Use existing independent-convergence support/error, never a blanket curvature loss."""
        support, error = evidence["support"], evidence["error"]
        shape = (len(Y), len(self.bk.k) - 4)
        if support.shape != shape or error.shape != shape:
            raise ValueError("Six-rapidity smoothness certificate shape mismatch")
        if support.dtype != torch.bool or error.dtype != torch.float64:
            raise ValueError("Smoothness support must be bool and errors FP64")
        if not bool(torch.isfinite(error).all() & (error >= 0).all()):
            raise ValueError("Invalid smoothness error envelope")
        self.smooth_certificate = dict(support=support, error=error)

    def terms(self, s):
        p, m = residuals(s, self.bk.k)
        pp = torch.stack([focused(v) for v in p])
        mm = torch.stack([focused(v) for v in m])
        orders = {k: f(s, s.new_tensor(Y)) for k, f in self.orders.items()}
        cc = torch.stack([orders[ordering.key(pair)].loss for pair in PAIRS])
        if self.calibration is None:
            self.calibration = dict(
                positive=pp.detach().clamp_min(1),
                strict=mm.detach().clamp_min(1),
                ordering=cc.detach().clamp_min(1),
            )
        pn, mn, cn = (
            pp / self.calibration["positive"],
            mm / self.calibration["strict"],
            cc / self.calibration["ordering"],
        )
        pl, ml = pn.sum() + pn.max(), mn.sum() + mn.max()
        total = pl + ml + cn.sum() + cn.max()
        self.last_smoothness_loss = s.new_zeros(())
        if self.smooth_certificate is not None:
            smooth, _ = restoration_terms(
                s,
                self.bk.k,
                objective="smoothness",
                smooth_support=self.smooth_certificate["support"],
                smooth_floor=self.smooth_certificate["error"],
            )
            if "smoothness" not in self.calibration:
                self.calibration["smoothness"] = smooth.detach().clamp_min(1)
            self.last_smoothness_loss = smooth
            total = total + smooth / self.calibration["smoothness"]
        return total, pl, ml, pp, mm, orders

    def forward(self, n):
        self.forward_calls += 1
        base = self.bk(n, log_c2=self.problem.model.log_c2.detach().clone())
        s0 = ordering.initial_filon(self.bk, n)
        full = torch.cat((s0[None], base.spectra))
        value, pl, ml, pp, mm, orders = self.terms(full)
        p, m = residuals(full, self.bk.k)
        metrics = dict(
            negative_count=(full < 0).sum(-1),
            floor_violations=(p > 0).sum(-1),
            positivity_max=p.relu().amax(-1),
            strict_violations=(m > 0).sum(-1),
            monotonicity_max=m.relu().amax(-1),
            rising_intervals=(full.diff(dim=-1) > 0).sum(-1),
            flat_intervals=(full.diff(dim=-1) == 0).sum(-1),
            minimum=full.amin(-1),
        )
        indices = torch.cat((base.indices.new_zeros(1), base.indices))
        out = ordering.FullResult(
            pl,
            ml,
            value,
            full,
            full.new_tensor(Y),
            indices,
            metrics,
            pp,
            mm,
            base.flow,
            base.timing,
            pl + ml,
            full,
            orders,
            base,
        )
        out.smoothness_status = (
            "pending independent certificate"
            if self.smooth_certificate is None
            else "active only on independently certified support"
        )
        out.smoothness_loss = self.last_smoothness_loss
        return out


def save_point(path, problem, out, n, audit, layer):
    old.save_evaluation(path, problem, out, n, audit)
    summary = spectrum_metrics(out.spectra.detach(), layer.bk.k)
    summary.update(
        total_loss=float(out.total_loss.detach()),
        positivity_loss=float(out.positivity_loss.detach()),
        monotonicity_loss=float(out.monotonicity_loss.detach()),
        calibration=old.jsonable(layer.calibration),
        extra_phase3_curvature_required=False,
    )
    old.write(path / "objectives.json", summary)
    np.savez_compressed(
        path / "full_spectra.npz",
        r=problem.r.cpu(),
        N0=n.detach().cpu(),
        k=layer.bk.k.cpu(),
        y=np.asarray(Y),
        spectrum=out.spectra.detach().cpu(),
    )
    return summary


def backward_point(problem, layer, path, prepared=None):
    path.mkdir(parents=True, exist_ok=True)
    parameters = list(problem.net.parameters())
    problem.model.zero_grad(set_to_none=True)
    started = time.perf_counter()
    _, original, _, _ = problem.data()
    go = old.flatten(torch.autograd.grad(original, parameters, retain_graph=True)).detach()
    if prepared is None:
        print("START_REAL_FORWARD", str(path), flush=True)
        n = problem.model(problem.r)
        out = layer(n)
    else:
        out, n = prepared
    n.retain_grad()
    old.sync()
    forward_done = time.perf_counter()
    print("START_COMBINED_BACKWARD", str(path), "loss", float(out.total_loss.detach()), flush=True)
    (original + out.total_loss).backward()
    old.sync()
    gp = old.flatten([p.grad for p in parameters]).detach() - go
    if not bool(torch.isfinite(gp).all() & torch.isfinite(go).all()):
        raise FloatingPointError("Nonfinite gradient; no clipping or replacement")
    np.savez_compressed(
        path / "gradient.npz",
        original=go.cpu(),
        spectral=gp.cpu(),
        N0_BK_and_Filon=n.grad.cpu(),
        parameter_names=np.asarray([k for k, _ in problem.net.named_parameters()]),
    )
    record = dict(
        original_norm=float(go.norm()),
        spectral_norm=float(gp.norm()),
        forward_seconds=forward_done - started,
        backward_seconds=time.perf_counter() - forward_done,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        C2=float(problem.model.c2().detach()),
        scope="Six spectra and three sorting terms; one native reverse; no phase3 curvature",
    )
    old.write(path / "backward.json", record)
    print("BACKWARD_DONE", record, flush=True)
    return out, n, gp


def setup(source=SOURCE):
    problem, base, _, meta = old.setup()
    saved = torch.load(source / "last.pt", map_location="cpu", weights_only=False)
    problem.model.load_state_dict(saved["model_state"], strict=True)
    config = copy.deepcopy(saved["config"])
    config["device"] = "cuda"
    config["constraints"]["log_curvature"]["enabled"] = False
    problem.config = config
    problem.reference_options = config["feasibility_then_fit"]["reference_initial_spectrum"]
    problem.reference_operators.clear()
    problem.model = PhysicalLogModel(problem.model)
    problem.model.log_c2.requires_grad_(False)
    problem.model.log_sigma0.requires_grad_(False)
    assert sum(p.numel() for p in problem.net.parameters()) == 15914
    bk = DifferentiableBKSpectralLoss(
        problem.r,
        base.k,
        replace(base.bk_config, C2=float(problem.model.c2().detach())),
        plan=base.plan,
        seed=7,
        profile=True,
        backward_mode="stage_cache",
    )
    return problem, bk, saved, meta


@torch.no_grad()
def initial_audit(problem):
    from src.validation import validate_structure

    hard = problem.protected_residuals(2)
    future = problem.protected_residuals(3)
    hardmax = {name: float(value.max()) for name, value in hard.items()}
    structure = validate_structure(
        problem.net, 513, gamma_cap=problem.config["physics"]["gamma_max"]
    )
    domain = problem.input_domain()
    n = problem.model(problem.r)
    _, loss, nc, charm = problem.data()
    quality = (
        float(nc) <= problem.config["constraints"]["NC_chi2_limit"]
        and float(charm) <= problem.config["constraints"]["charm_chi2_limit"]
    )
    return dict(
        passed=all(v <= 0 for v in hardmax.values())
        and structure["passed"]
        and structure["gamma_conditions_pass"]
        and domain["passed"]
        and bool(torch.isfinite(n).all() & (n.diff() >= 0).all())
        and quality,
        phase2_hard_residual_max=hardmax,
        phase3_additional_residual_max={
            k: float(v.max()) for k, v in future.items() if k not in hard
        },
        phase3_scope="Diagnostics/restoration, not falsely declared pre-existing feasible guards",
        structure=structure,
        input_domain=domain,
        original_loss=float(loss),
        NC=float(nc),
        charm=float(charm),
        source_data_quality_pass=quality,
        original_chi2_cap=CAP,
        chi2_cap_pass=float(loss) <= CAP,
    )


def spectrum_metrics(s, k):
    pos, mono = residuals(s, k)
    pp = torch.stack([focused(v) for v in pos])
    mm = torch.stack([focused(v) for v in mono])
    high, valid = slope_anomaly(s, k)
    orders = {}
    from nlo_torch.spectral_refiner import CrossRapiditySpectralLoss

    for pair in AUDIT_PAIRS:
        result = CrossRapiditySpectralLoss(k, rapidities=pair, mean_square_weight=1.0)(
            s, k.new_tensor(Y)
        )
        orders[ordering.key(pair)] = old.jsonable(result.metrics)
    return old.jsonable(
        dict(
            y=Y,
            negative_count=(s < 0).sum(-1),
            floor_violations=(pos > 0).sum(-1),
            rising_intervals=(s.diff(dim=-1) > 0).sum(-1),
            strict_violations=(mono > 0).sum(-1),
            flat_intervals=(s.diff(dim=-1) == 0).sum(-1),
            minimum=s.amin(-1),
            per_positivity=pp,
            per_monotonicity=mm,
            positivity_max=pos.relu().amax(-1),
            monotonicity_max=mono.relu().amax(-1),
            ordering=orders,
            smoothness=dict(
                valid_positive_stencils=valid.sum(-1),
                highpass_max=torch.where(valid, high.abs(), 0).amax(-1),
                status="uncertified; awaits positivity/strict restoration and convergence",
                training_support_points=0,
            ),
        )
    )


def audit_source(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    if (root / "input_provenance.json").exists():
        raise FileExistsError("Preserve existing source audit")
    started = time.perf_counter()
    problem, bk, source, meta = setup(args.source)
    archive = args.source / "bk_evolution_k1fin_corrected"
    a = np.load(archive / "evolution.npz")
    b = np.load(archive / "spectra.npz")
    with torch.no_grad():
        n = problem.model(problem.r)
        assert np.array_equal(problem.r.cpu(), a["r"])
        error = float(np.max(abs(n.cpu().numpy() - a["N"][0])))
        assert error < 1e-14
        assert np.array_equal(bk.k.cpu(), b["k"])
        cached = spectrum_metrics(bk.k.new_tensor(b["S_BK"]), bk.k)
        audit = initial_audit(problem)
    old.write(
        root / "input_provenance.json",
        dict(
            source=str(args.source / "last.pt"),
            source_sha256=old.sha(args.source / "last.pt"),
            source_iteration=source["iteration"],
            source_commit="58c7266",
            initial=scalar_values(problem),
            network_parameters=15914,
            max_N0_archive_difference=error,
            original_phase3_resource_setup=meta,
            target_rapidities=Y,
            ordering_pairs=PAIRS,
            ordering_window=[2.0, 11.0],
            ordering_margin=0.0,
            original_loss_cap=CAP,
            initial_hard_policy="Preserve source phase2 constraints and structural gamma",
            additional_shape_policy="New shape residuals restore infeasibility; no fabricated pass",
            smoothness_policy="Existing slope_anomaly/certificate; no log of nonpositive spectra",
        ),
    )
    old.write(root / "source_initial_audit.json", audit)
    old.write(root / "cached_500000_metrics.json", cached)
    torch.save(source, root / "source_phase2.pt")
    np.savez_compressed(
        root / "source.npz",
        r=problem.r.cpu(),
        N0=n.cpu(),
        k=bk.k.cpu(),
        y=np.asarray(Y),
        spectrum500000=b["S_BK"],
    )
    old.write(root / "audit_timing.json", dict(seconds=time.perf_counter() - started))
    print("SOURCE", old.jsonable(dict(initial=audit, cached=cached)), flush=True)
    return problem, bk, source


def baseline(args):
    root = args.output
    if (root / "baseline/objectives.json").exists():
        raise FileExistsError("Preserve existing real baseline")
    problem, bk, source, _ = setup(args.source)
    layer = SixRapidityLoss(bk, problem)
    out, n, gp = backward_point(problem, layer, root / "baseline")
    audit = initial_audit(problem)
    summary = save_point(root / "baseline", problem, out, n, audit, layer)
    torch.save(
        dict(
            joint_state=copy.deepcopy(problem.model.state_dict()),
            model_state=problem.model.legacy_state(),
            source_optimizer_state=source["feasible_lbfgs"],
            source_checkpoint=str(args.source / "last.pt"),
            N0=n.detach().cpu(),
            r=problem.r.cpu(),
            k=bk.k.cpu(),
            gradient=gp.cpu(),
            calibration=layer.calibration,
            metrics=summary,
            initial=audit,
            gradient_coupling=float(problem.model.c2().detach()),
        ),
        root / "baseline/state.pt",
    )
    print("BASELINE_SAVED", summary["total_loss"], summary["negative_count"], flush=True)


def remove_extra_curvature(args):
    """Exactly remove the separable cheap old term; do not rerun native BK."""
    root = args.output
    target = root / "baseline_no_extra_curvature"
    target.mkdir(parents=True, exist_ok=True)
    if (target / "state.pt").exists():
        raise FileExistsError("Preserve the objective correction")
    problem, bk, _, _ = setup(args.source)
    old_state = torch.load(
        root / "baseline/state.pt", map_location=problem.r.device, weights_only=False
    )
    assert all(
        torch.equal(v, old_state["joint_state"][k]) for k, v in problem.model.state_dict().items()
    )
    problem.config["constraints"]["log_curvature"]["enabled"] = True
    try:
        curve = problem.protected_residuals(3)["log_curvature_nonpositive_Y0"]
        term = focused(curve) / old_state["calibration"]["curve"]
        gc0 = old.flatten(torch.autograd.grad(term, list(problem.net.parameters()))).detach()
    finally:
        problem.config["constraints"]["log_curvature"]["enabled"] = False
    corrected = copy.deepcopy(old_state)
    corrected["gradient"] = old_state["gradient"] - gc0
    corrected["calibration"].pop("curve")
    layer = SixRapidityLoss(bk, problem)
    layer.calibration = corrected["calibration"]
    s = bk.k.new_tensor(np.load(root / "baseline/full_spectra.npz")["spectrum"])
    loss, *_ = layer.terms(s)
    metrics = copy.deepcopy(old_state["metrics"])
    metrics.pop("curvature_loss")
    metrics.pop("curvature_max")
    metrics.update(
        total_loss=float(loss.detach()),
        calibration=old.jsonable(corrected["calibration"]),
        phase3_extra_curvature_required=False,
    )
    corrected.update(
        metrics=metrics,
        config=copy.deepcopy(problem.config),
        objective="six_rapidity_no_phase3_curvature",
        native_recomputations_for_correction=0,
    )
    torch.save(corrected, target / "state.pt")
    np.savez_compressed(
        target / "gradient.npz",
        previous_total=old_state["gradient"].cpu(),
        removed_initial_curvature=gc0.cpu(),
        spectral=corrected["gradient"].cpu(),
    )
    record = dict(
        reason="User explicitly removed phase3 extra curvature condition",
        old_loss=old_state["metrics"]["total_loss"],
        new_loss=float(loss.detach()),
        removed_term=float(term.detach()),
        removed_gradient_norm=float(gc0.norm()),
        corrected_gradient_norm=float(corrected["gradient"].norm()),
        native_forward=0,
        native_backward=0,
        C2=float(problem.model.c2().detach()),
        six_rapidity_and_three_ordering_terms_unchanged=True,
    )
    old.write(target / "correction.json", record)
    old.write(target / "objectives.json", metrics)
    print("REMOVED_EXTRA_CURVATURE", record, flush=True)


def rejection(before, after, audit):
    reasons = []
    if not audit["passed"] or not audit["chi2_cap_pass"]:
        reasons.append("source_initial_or_fit_guard")
    if after["total_loss"] >= before["total_loss"] - 1e-8 * max(1.0, before["total_loss"]):
        reasons.append("no_meaningful_combined_restoration")
    for i, y in enumerate(Y):
        for family in ("per_positivity", "per_monotonicity"):
            tolerance = 128 * torch.finfo(torch.float64).eps * max(1.0, before[family][i])
            if (before[family][i] == 0 and after[family][i] > 0) or (
                after[family][i] > before[family][i] + tolerance
            ):
                reasons.append(f"Y{y:g}_{family}_increased")
    for pair in PAIRS:
        key = ordering.key(pair)
        for field in ("loss", "focused_loss", "maximum_violation"):
            b, a = before["ordering"][key][field], after["ordering"][key][field]
            if a > b + 128 * torch.finfo(torch.float64).eps * max(1.0, b):
                reasons.append(key + "_" + field + "_increased")
    for pair in AUDIT_PAIRS:
        key = ordering.key(pair)
        if before["ordering"][key]["violations"] == 0 and after["ordering"][key]["violations"] > 0:
            reasons.append(key + "_protected_ordering_lost")
    return reasons


def checkpoint(problem, source, layer, audit, metrics, update, *, accepted=False, high=None):
    return dict(
        format=source["format"],
        phase=4,
        iteration=source["iteration"] + update,
        experiment="phase4_from_phase2_six_rapidity",
        config=copy.deepcopy(problem.config),
        original_source_config=source["config"],
        model_state=problem.model.legacy_state(),
        joint_state=copy.deepcopy(problem.model.state_dict()),
        original_optimizers=source["optimizers"],
        original_feasible_lbfgs=source["feasible_lbfgs"],
        optimizer_note="Original objective L-BFGS archived; new objective uses existing reduced QP",
        N0=problem.model(problem.r).detach().cpu(),
        r=problem.r.cpu(),
        k=layer.bk.k.cpu(),
        C2=float(problem.model.c2().detach()),
        sigma0=float(problem.model.sigma0().detach()),
        calibration=layer.calibration,
        metrics=metrics,
        original_initial_audit=audit,
        accepted=accepted,
        final_500000=high,
        spectral_gradient=None,
        gradient_note="No stale gradient relabeled as a final-point gradient",
        historical_acceptance_gate="unpassed_unchanged",
        source_checkpoint=str(SOURCE / "last.pt"),
        spectral_constraint_config=constraint_config(),
    )


def archive_final(args):
    """Pack measured trajectories and explicit target/control metadata, CPU only."""
    root = args.output
    path = root / "final.pt"
    backup = root / "final_before_archive_enrichment.pt"
    if backup.exists() and old.sha(backup) != old.sha(path):
        raise FileExistsError("Preserve checkpoint enrichment history")
    import shutil

    if not backup.exists():
        shutil.copy2(path, backup)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    rows = json.loads((root / "training_history.json").read_text())
    last = rows[-1]
    data = np.load(Path(last["path"]) / "state.npz")
    full = np.load(Path(last["path"]) / "full_spectra.npz")
    assert np.array_equal(saved["N0"].numpy(), data["N0"])
    saved.update(
        spectral_constraint_config=constraint_config(),
        trajectory_y=torch.from_numpy(data["flow_y"].copy()),
        trajectory_N=torch.from_numpy(data["NrY"].copy()),
        spectra=torch.from_numpy(full["spectrum"].copy()),
        spectra_y=torch.from_numpy(full["y"].copy()),
        primary_archive=last["path"],
        primary_replay_path=str(Path(last["path"]) / "replay.pt"),
        high_budget_archive=str(root / "final_500000"),
        controller=dict(
            method="existing reduced-QP",
            metric="network",
            completed_updates=len(rows),
            last_trust_radius=last["trust_radius"],
            next_trust_radius=min(0.008, last["trust_radius"] * 1.5),
            C2="fixed source value",
            sigma0="bounded original-model profiling",
        ),
    )
    torch.save(saved, path)
    old.write(
        root / "checkpoint_enrichment.json",
        dict(
            before_sha256=old.sha(backup),
            after_sha256=old.sha(path),
            numeric_recomputation=False,
            native_forward=0,
            native_backward=0,
            stored_trajectory_shape=list(saved["trajectory_N"].shape),
            stored_spectra_shape=list(saved["spectra"].shape),
        ),
    )
    refs = []
    for index, row in enumerate(rows[:-1], 2):
        gradient = root / f"update_{index:02d}" / "gradient/gradient.npz"
        refs.append(
            dict(
                gradient=str(gradient),
                neural_checkpoint=str(Path(row["path"]) / "state.pt"),
                C2=saved["C2"],
                scope="Gradient at the preceding accepted neural state",
            )
        )
    old.write(
        root / "gradient_references.json",
        dict(
            final_point_gradient_computed=False,
            corrected_initial="baseline_no_extra_curvature/gradient.npz",
            updated=refs,
        ),
    )
    print(
        "ARCHIVED_FINAL",
        saved["iteration"],
        saved["trajectory_N"].shape,
        saved["spectra"].shape,
        flush=True,
    )


def train(args):
    from phase4_joint_scalars import profile_sigma

    root = args.output
    if (root / "training_status.json").exists():
        raise FileExistsError("Preserve existing experiment")
    started = time.perf_counter()
    problem, bk, source, _ = setup(args.source)
    from src.feasible import assign, project_direction, vector

    baseline_path = root / "baseline_no_extra_curvature/state.pt"
    if not baseline_path.exists():
        baseline_path = root / "baseline/state.pt"
    saved = torch.load(baseline_path, map_location=problem.r.device, weights_only=False)
    if "curve" in saved["calibration"]:
        raise ValueError("Legacy extra-curvature baseline must be corrected before training")
    assert saved["gradient_coupling"] == float(problem.model.c2().detach())
    assert all(
        torch.equal(v, saved["joint_state"][k]) for k, v in problem.model.state_dict().items()
    )
    layer = SixRapidityLoss(bk, problem)
    layer.calibration = saved["calibration"]
    parameters = list(problem.net.parameters())
    optimizer = torch.optim.SGD(parameters, lr=1.0, momentum=0.0)
    gradient = saved["gradient"].detach()
    metrics = saved["metrics"]
    initial = copy.deepcopy(metrics)
    cached = np.load(root / "source.npz")
    high_before = spectrum_metrics(bk.k.new_tensor(cached["spectrum500000"]), bk.k)
    high_total, *_ = layer.terms(bk.k.new_tensor(cached["spectrum500000"]))
    high_before.update(total_loss=float(high_total.detach()))
    history = []
    trials = []
    radius = 0.001
    stop = "update_budget"
    old.write(root / "training_status.json", dict(status="running_experimental", updates=0))
    prepared = None
    for update in range(1, args.updates + 1):
        if update > 1:
            _, _, gradient = backward_point(
                problem, layer, root / f"update_{update:02d}" / "gradient", prepared
            )
            prepared = None
        origin = vector(parameters).clone()
        transaction = old.NetworkTransaction(problem.model, optimizer)
        accepted = False
        for attempt in range(4):
            transaction.restore()
            local_radius = radius * (0.5**attempt)
            proposed = -gradient / gradient.norm() * local_radius

            def constraints():
                hard = problem.protected_residuals(2)
                strict = problem.protected_residuals(3)["strict_decrease_Y0"]
                values = [
                    problem.optimization_domain_constraints(),
                    strict.topk(32).values,
                    (problem.data()[1] - CAP).reshape(1),
                ]
                values += [g.flatten().topk(min(32, g.numel())).values for g in hard.values()]
                return torch.cat(values)

            direction, active = project_direction(
                parameters,
                proposed,
                constraints,
                active_margin=0.1,
                inward_bias=0.02,
                solver="reduced_qp",
            )
            direction *= min(1.0, local_radius / max(float(direction.norm()), 1e-300))
            path = root / f"update_{update:02d}" / f"candidate_{attempt + 1:02d}"
            path.mkdir(parents=True, exist_ok=True)
            assign(parameters, origin + direction)
            sigma = profile_sigma(problem, *map(float, problem.model.log_bounds[1]))
            audit = initial_audit(problem)
            record = dict(
                update=update,
                attempt=attempt + 1,
                trust_radius=local_radius,
                actual_parameter_norm=float(direction.norm()),
                active_rows=active,
                predicted_decrease=-float(gradient @ direction),
                initial=audit,
                sigma_profile=sigma,
            )
            if not audit["passed"] or not audit["chi2_cap_pass"]:
                record.update(
                    status="rejected_cheap",
                    reasons=["source_initial_or_fit_guard"],
                    BK_forward=False,
                )
                trials.append(record)
                old.write(path / "decision.json", record)
                continue
            t = time.perf_counter()
            n = problem.model(problem.r)
            out = layer(n)
            old.sync()
            after = save_point(path, problem, out, n, audit, layer)
            reasons = rejection(metrics, after, audit)
            record.update(
                status="rejected_dynamic" if reasons else "accepted_low_pending_high",
                reasons=reasons,
                BK_forward=True,
                forward_seconds=time.perf_counter() - t,
                before=metrics,
                after=after,
                path=str(path),
                actual_decrease=metrics["total_loss"] - after["total_loss"],
            )
            trials.append(record)
            old.write(path / "decision.json", record)
            old.write(root / "training_trials.json", trials)
            print(
                "CANDIDATE",
                update,
                attempt + 1,
                "loss",
                after["total_loss"],
                "reasons",
                reasons,
                flush=True,
            )
            if reasons:
                del out, n
                gc.collect()
                continue
            history.append(record)
            metrics = after
            prepared = (out, n)
            accepted = True
            torch.save(
                checkpoint(problem, source, layer, audit, metrics, update), path / "state.pt"
            )
            torch.save(checkpoint(problem, source, layer, audit, metrics, update), root / "last.pt")
            old.write(root / "training_history.json", history)
            old.write(
                root / "training_status.json",
                dict(
                    status="running_experimental",
                    updates=len(history),
                    last_loss=metrics["total_loss"],
                    last_violations=metrics["negative_count"],
                ),
            )
            radius = min(0.008, local_radius * 1.5)
            break
        if not accepted:
            transaction.restore()
            stop = "no_componentwise_feasible_descent_at_current_direction"
            break
    high = dict(executed=False, passed=False)
    if history:
        del prepared
        gc.collect()
        hb = DifferentiableBKSpectralLoss(
            problem.r,
            bk.k,
            replace(bk.bk_config, MCINTPOINTS=500000),
            plan=bk.plan,
            seed=7,
            profile=True,
            backward_mode="stage_cache",
        )
        hl = SixRapidityLoss(hb, problem)
        hl.calibration = layer.calibration
        audit = initial_audit(problem)
        t = time.perf_counter()
        with torch.no_grad():
            n = problem.model(problem.r)
            out = hl(n)
            after = save_point(root / "final_500000", problem, out, n, audit, hl)
        reasons = rejection(high_before, after, audit)
        high = dict(
            executed=True,
            passed=not reasons,
            before=high_before,
            after=after,
            reasons=reasons,
            seconds=time.perf_counter() - t,
        )
        old.write(root / "high_budget_validation.json", high)
        torch.save(
            checkpoint(
                problem,
                source,
                layer,
                audit,
                metrics,
                len(history),
                accepted=high["passed"],
                high=high,
            ),
            root / ("final.pt" if high["passed"] else "failed_high_budget_candidate.pt"),
        )
    old.write(
        root / "training_status.json",
        dict(
            status="complete_experimental",
            updates=len(history),
            stop=stop,
            initial=initial,
            final=metrics,
            high=high,
            total_seconds=time.perf_counter() - started,
            BK_candidate_forwards=sum(r["BK_forward"] for r in trials),
            new_native_backwards=len(list(root.glob("update_*/gradient/backward.json"))),
            baseline_native_backwards=1,
            C2=float(problem.model.c2().detach()),
            sigma0=float(problem.model.sigma0().detach()),
            original_loss=initial_audit(problem)["original_loss"],
            smoothness="not certified; no complete six-rapidity smoothness claim",
            acceptance_gate="unpassed_unchanged",
        ),
    )
    print("TRAIN_COMPLETE", len(history), stop, high["passed"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument(
        "--phase",
        choices=("audit", "baseline", "remove-extra-curvature", "train", "archive"),
        default="audit",
    )
    p.add_argument("--updates", type=int, default=3)
    args = p.parse_args()
    if args.phase == "audit":
        audit_source(args)
    elif args.phase == "baseline":
        baseline(args)
    elif args.phase == "remove-extra-curvature":
        remove_extra_curvature(args)
    elif args.phase == "archive":
        archive_final(args)
    else:
        train(args)
