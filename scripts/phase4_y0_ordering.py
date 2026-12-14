"""Background FP64 NN fine tuning with a matched-plan differentiable Y0 anchor.

Experimental ordering only. Existing BK, stage-cache adjoint and initial hard
guards are reused. One real trajectory and one combined VJP per gradient point.
"""

import argparse
import copy
import csv
import fcntl
import gc
import os
import shutil
import time
import traceback
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import phase4_network_finetuning as old
import torch
from cross_rapidity_network_finetuning import groups, pair_analysis

from nlo_torch.numerics.momentum_differentiable import fourier_bessel_differentiable
from nlo_torch.spectral_refiner import BKSpectralLossResult, CrossRapiditySpectralLoss

SOURCE = old.OUTPUT.parent / "phase4_cross_rapidity"
OUTPUT = old.OUTPUT.parent / "phase4_y0_ordering"
Y = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)
ALL_PAIRS = ((0, 2), (2, 4), (0, 4), (0, 6), (0, 8), (0, 10))
WINDOW = (2.0, 11.0)


def key(pair):
    return f"{pair[0]}_{pair[1]}"


def initial_filon(layer, n):
    # Same r[:-1], quintic log-N, moments, taper, normalization and plan as Y>0.
    return fourier_bessel_differentiable(layer.r[:-1], n[:-1], layer.k, plan=layer.plan)


def preflight(problem, layer, source, output):
    n = problem.model(problem.r)
    assert torch.equal(n.detach().cpu(), source["N0"])
    s0 = initial_filon(layer, n)
    before = np.load(SOURCE / "reweighted_update_03/try_00/state.npz")
    high = np.load(SOURCE / "final_500000_seed7/state.npz")
    s = torch.cat((s0[None], layer.k.new_tensor(before["spectrum"])), 0)
    s_high = torch.cat((s0[None], layer.k.new_tensor(high["spectrum"])), 0)
    y = layer.k.new_tensor(Y)
    mask = (layer.k >= 2) & (layer.k <= 11)
    evidence = {}
    active = [(0, 2), (2, 4)]
    for pair in ALL_PAIRS:
        i, j = Y.index(pair[0]), Y.index(pair[1])
        loss = CrossRapiditySpectralLoss(layer.k, rapidities=pair, mean_square_weight=1.0)
        lo, hi = loss(s, y), loss(s_high, y)
        dl, dh = s[j] - s[i], s_high[j] - s_high[i]
        stable = mask & (dl < 0) & (dh < 0) & (-dl > 3 * (dl - dh).abs())
        if pair not in active and bool(stable.any()):
            active.append(pair)
        evidence[key(pair)] = dict(
            low=old.jsonable(lo.metrics),
            high=old.jsonable(hi.metrics),
            stable_negative_nodes=int(stable.sum()),
            analysis=pair_analysis(layer.k.cpu().numpy(), s[[i, j]].detach().cpu().numpy()),
            full_grid_crossings_diagnostic_only=True,
        )
    primary = float(source["row"]["objectives"]["primary"]["total"])
    weights = {}
    for pair in active:
        value = evidence[key(pair)]["low"]["loss"]
        weights[key(pair)] = (
            source["cross_weight"]
            if pair == (2, 4)
            else 0.25 * primary / value
            if value > 0
            else 0.0
        )
    np.savez_compressed(
        output / "source_spectra.npz",
        r=layer.r.cpu(),
        k=layer.k.cpu(),
        N0=n.detach().cpu(),
        y=np.asarray(Y),
        spectrum100000=s.detach().cpu(),
        spectrum500000=s_high.detach().cpu(),
    )
    result = dict(
        active_pairs=active,
        protected_pairs=[p for p in ALL_PAIRS if p not in active],
        weights=weights,
        window=WINDOW,
        margin=0.0,
        relative_gap=0.0,
        experimental=True,
        evidence=evidence,
        normal_low_crossings_excluded=True,
        outside_window="Audited as diagnostics only; no high-k asymptotic ordering imposed",
        matched_Filon=True,
        Y0_requires_grad=s0.requires_grad,
        numerical_scope="Existing 100k/500k trajectories only; no extra BK or large audit",
    )
    old.write(output / "preflight.json", result)
    return result


@dataclass
class FullResult(BKSpectralLossResult):
    primary_loss: torch.Tensor
    full_spectra: torch.Tensor
    ordering: dict
    base_result: object


class AnchoredLoss(torch.nn.Module):
    def __init__(self, bk, config):
        super().__init__()
        self.bk = bk
        self.active = [tuple(p) for p in config["active_pairs"]]
        self.weights = config["weights"]
        self.y = bk.k.new_tensor(Y)
        self.orders = torch.nn.ModuleDict(
            {
                key(p): CrossRapiditySpectralLoss(bk.k, rapidities=p, mean_square_weight=1.0)
                for p in ALL_PAIRS
            }
        )
        self.forward_calls = 0
        self.relative_gap = 0.0

    def compose(self, base, full):
        orders = {k: module(full, self.y) for k, module in self.orders.items()}
        value = base.total_loss + sum(
            self.weights[key(p)] * orders[key(p)].loss for p in self.active
        )
        v = {f.name: getattr(base, f.name) for f in fields(BKSpectralLossResult)}
        v["total_loss"] = value
        return FullResult(
            **v, primary_loss=base.total_loss, full_spectra=full, ordering=orders, base_result=base
        )

    def forward(self, n):
        self.forward_calls += 1
        base = self.bk(n)
        started = time.perf_counter()
        s0 = initial_filon(self.bk, n)  # live Tensor, never reconstructed from an array
        out = self.compose(base, torch.cat((s0[None], base.spectra), 0))
        old.sync()
        out.timing = dict(base.timing, Y0_and_ordering_s=time.perf_counter() - started)
        return out

    def set_relative_gap(self, fraction, supports=None):
        self.relative_gap = float(fraction)
        for p in self.active:
            self.orders[key(p)] = CrossRapiditySpectralLoss(
                self.bk.k,
                rapidities=p,
                mean_square_weight=1.0,
                relative_gap=fraction,
                support=None if supports is None else supports[key(p)],
            )


def metrics(out, layer):
    primary = old.metrics(out)
    primary["total"] = float(out.primary_loss.detach())
    s = out.full_spectra.detach()
    k = layer.bk.k
    window = (k >= 2) & (k <= 11)
    ratios = {}
    zero_audit = {}
    for p in ALL_PAIRS:
        i, j = Y.index(p[0]), Y.index(p[1])
        gap = (s[j] - s[i])[window]
        zero_audit[key(p)] = dict(violations=int((gap < 0).sum()), minimum_gap=float(gap.min()))
    for i, y in enumerate(Y[1:], 1):
        good = (
            window & torch.isfinite(s[0]) & torch.isfinite(s[i]) & (s[0] > 1e-12) & (s[i] > 1e-12)
        )
        ratio = s[i, good] / s[0, good]
        ratios[str(int(y))] = dict(
            points=int(good.sum()),
            minimum=float(ratio.min()) if len(ratio) else None,
            maximum=float(ratio.max()) if len(ratio) else None,
            contact_1pct=int(((ratio - 1).abs() <= 0.01).sum()),
        )
    return dict(
        primary=primary,
        ordering={k: old.jsonable(v.metrics) for k, v in out.ordering.items()},
        ratios_to_Y0=ratios,
        zero_margin_ordering=zero_audit,
        joint_spectral_loss=float(out.total_loss.detach()),
        relative_gap=layer.relative_gap,
        experimental=True,
    )


def save_state(path, problem, out, n, audit, layer):
    path.mkdir(parents=True, exist_ok=True)
    # Original serializer preserves all five target spectra and complete replay.
    old.save_evaluation(path, problem, out, n, audit)
    summary = metrics(out, layer)
    s = out.full_spectra.detach().cpu().numpy()
    k = layer.bk.k.cpu().numpy()
    summary["intervals"] = {}
    for p in ALL_PAIRS:
        i, j = Y.index(p[0]), Y.index(p[1])
        d = s[j] - s[i]
        summary["intervals"][key(p)] = groups(k, (k >= 2) & (k <= 11) & (d < 0))
    old.write(path / "objectives.json", summary)
    np.savez_compressed(
        path / "full_spectra.npz",
        r=problem.r.cpu(),
        N0=n.detach().cpu(),
        k=k,
        y=np.asarray(Y),
        spectrum=s,
    )
    return summary


def rejection(before, after, audit, old_chi, new_chi, weight, layer):
    reasons = [
        r
        for r in old.rejection_reasons(
            before["primary"], after["primary"], audit, old_chi, new_chi, weight
        )
        if r not in ["combined_loss_not_decreased"]
    ]
    for p in ALL_PAIRS:
        name = key(p)
        b, a = before["ordering"][name], after["ordering"][name]
        if p in layer.active:
            for field in ["focused_loss", "mean_square_violation", "maximum_violation"]:
                if a[field] > b[field]:
                    reasons.append(name + "_" + field + "_increased")
        elif b["violations"] == 0 and a["violations"] > 0:
            reasons.append(name + "_protected_ordering_lost")
        if (
            before["zero_margin_ordering"][name]["violations"] == 0
            and after["zero_margin_ordering"][name]["violations"] > 0
        ):
            reasons.append(name + "_restored_zero_margin_ordering_lost")
    actual = (
        old_chi
        + weight * before["joint_spectral_loss"]
        - new_chi
        - weight * after["joint_spectral_loss"]
    )
    if actual <= 64 * torch.finfo(torch.float64).eps * max(1.0, abs(old_chi)):
        reasons.append("joint_score_no_meaningful_decrease")
    if after["joint_spectral_loss"] >= before["joint_spectral_loss"]:
        reasons.append("spectral_objective_not_decreased")
    return reasons, actual


def progress(output, status, history, **extra):
    record = dict(status=status, accepted_updates=len(history), **extra)
    old.write(output / "status.json", record)
    rows = []
    for h in history:
        m = h["after"]
        r = dict(
            update=h["update"],
            original_loss=h["original_after"],
            primary_loss=m["primary"]["total"],
            joint_spectral_loss=m["joint_spectral_loss"],
            spectral_weight=h["weight"],
            elapsed_s=h["elapsed_s"],
        )
        for name, v in m["ordering"].items():
            for f in [
                "loss",
                "focused_loss",
                "mean_square_violation",
                "violations",
                "violation_width_k",
                "violation_width_logk",
                "minimum_difference",
            ]:
                r[name + "_" + f] = v[f]
        for i, y in enumerate([2, 4, 6, 8, 10]):
            for f in [
                "negative_count",
                "floor_violations",
                "rising_intervals",
                "flat_intervals",
                "strict_violations",
            ]:
                r[f"Y{y}_{f}"] = m["primary"][f][i]
            r[f"Y{y}_to_Y0_ratio_min"] = m["ratios_to_Y0"][str(y)]["minimum"]
        rows.append(r)
    if rows:
        with (output / "updates.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    lines = [
        "# Experimental Phase4 Y0 ordering",
        "",
        f"Status: {status}",
        f"Accepted network updates: {len(history)}",
        "",
        "Source: ec8bd20 phase4_cross_rapidity/final.pt; original C2/sigma0 fixed.",
        "Matched formal Filon plan for Y0 and all five evolved targets.",
        "Sorting uses max+Top32 plus full-window mean square, margin=0.",
        "Original initial hard guards and original loss cap 2.2999 unchanged.",
        "Historical gradient acceptance remains unpassed; ordering is experimental.",
        "",
    ]
    if history:
        a = history[-1]["after"]
        lines += [
            f"Latest primary loss: {a['primary']['total']:.12g}",
            f"Latest original loss: {history[-1]['original_after']:.12g}",
            "",
        ]
        lines += [
            "| Pair | Loss | Violations | Width(log k) | Min raw gap |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, v in a["ordering"].items():
            lines.append(
                f"| {name} | {v['loss']:.6g} | {v['violations']} | "
                f"{v['violation_width_logk']:.6g} | {v['minimum_difference']:.6g} |"
            )
    lines += [
        "",
        "Final 500000 validation is pending unless final_500000/objectives.json exists.",
        "Do not interpret a running/pending job as completed validation.",
    ]
    (output / "RUN_REPORT.md").write_text("\n".join(lines) + "\n")


def goal(m, layer):
    return m["primary"]["total"] == 0 and all(
        m["ordering"][key(p)]["violations"] == 0 for p in layer.active
    )


def optimize(
    problem,
    layer,
    source,
    optimizer,
    output,
    updates,
    weight,
    step_limit,
    history=None,
    prepared=None,
    branch=False,
):
    from src.feasible import assign, project_direction, vector

    history = [] if history is None else history
    params = list(problem.net.parameters())
    last_checkpoint = source
    reason = "maximum_updates"
    for index in range(len(history) + 1, updates + 1):
        started = time.perf_counter()
        path = output / f"update_{index:02d}"
        path.mkdir(exist_ok=False)
        audit = old.initial_audit(problem)
        if not (audit["passed"] and audit["chi2_cap_pass"]):
            raise RuntimeError("Accepted parent lost an original hard condition")
        if prepared is None:
            n = problem.model(problem.r)
            out = layer(n)
        else:
            out, n = prepared
        before = save_state(path, problem, out, n, audit, layer)
        if goal(before, layer):
            prepared = (out, n)
            reason = "all_requested_zero_margin_goals_met"
            break
        torch.cuda.reset_peak_memory_stats()
        ref_weight = weight
        out, n, go, gs, timing = old.combined_backward(
            problem, layer, path, ref_weight, prepared=(out, n)
        )
        norm = float(gs.norm())
        if not (norm > 0 and torch.isfinite(gs).all()):
            prepared = None
            reason = "no_finite_nonzero_spectral_gradient"
            break
        # Exact same-VJP reweighting. Coefficient is frozen during each candidate test.
        weight = max(ref_weight, 1.1 * float(go.norm()) / norm)
        old.write(
            path / "weight_control.json",
            dict(
                reference_weight=ref_weight,
                active_weight=weight,
                original_gradient_norm=float(go.norm()),
                spectral_gradient_norm=norm,
                additional_BK_backward=0,
                additional_BK_forward=0,
                formula="g_active = g_original + active_weight*g_spectral",
                fixed_during_candidate=True,
            ),
        )
        start_theta = vector(params).clone()
        snapshot = old.NetworkTransaction(problem.model, optimizer)
        del out, n
        prepared = None
        gc.collect()
        accepted = False
        dynamic = 0
        trial = 0
        for factor in [1.0, 1.5, 2.5, 4.0]:
            trial_weight = weight * factor
            trial_g = go + trial_weight * gs
            for shrink in [1.0, 0.5, 0.25]:
                tpath = path / f"try_{trial:02d}"
                tpath.mkdir(exist_ok=False)
                trial += 1
                snapshot.restore()
                offset = 0
                for p in params:
                    p.grad = trial_g[offset : offset + p.numel()].view_as(p).clone()
                    offset += p.numel()
                optimizer.step()
                proposed = vector(params) - start_theta
                radius = step_limit * shrink
                proposed *= min(1.0, radius / max(float(proposed.norm()), 1e-300))
                assign(params, start_theta)
                delta, active = project_direction(
                    params,
                    proposed,
                    lambda: problem.spectrum_projection_constraints(3),
                    active_margin=0.1,
                    inward_bias=0.02,
                    solver="reduced_qp",
                )
                delta *= min(1.0, radius / max(float(delta.norm()), 1e-300))
                predicted = -float(trial_g @ delta)
                pred_spec = -float(gs @ delta)
                rec = dict(
                    weight=trial_weight,
                    step_limit=radius,
                    step_actual=float(delta.norm()),
                    predicted_joint_decrease=predicted,
                    predicted_spectral_decrease=pred_spec,
                    active_initial_rows=active,
                )
                # Reject wrong local directions BEFORE any expensive evolution.
                if (
                    predicted
                    <= 64 * torch.finfo(torch.float64).eps * max(1.0, audit["original_loss"])
                    or pred_spec
                    <= 64 * torch.finfo(torch.float64).eps * max(1.0, before["joint_spectral_loss"])
                    or audit["original_loss"] + float(go @ delta) > 2.2999
                ):
                    rec.update(status="rejected_prediction", reasons=["non_descent_or_linear_cap"])
                    old.write(tpath / "decision.json", rec)
                    snapshot.restore()
                    continue
                assign(params, start_theta + delta)
                ca = old.initial_audit(problem)
                cn = problem.model(problem.r)
                np.savez_compressed(
                    tpath / "candidate.npz", N0=cn.detach().cpu(), parameter_delta=delta.cpu()
                )
                if not (ca["passed"] and ca["chi2_cap_pass"]):
                    rec.update(status="rejected_initial", initial=ca)
                    old.write(tpath / "decision.json", rec)
                    snapshot.restore()
                    del cn
                    continue
                dynamic += 1
                candidate = layer(cn)
                after = save_state(tpath, problem, candidate, cn, ca, layer)
                reject, actual = rejection(
                    before,
                    after,
                    ca,
                    audit["original_loss"],
                    ca["original_loss"],
                    trial_weight,
                    layer,
                )
                rec.update(
                    status="rejected_dynamic" if reject else "accepted_experimental",
                    initial=ca,
                    reasons=reject,
                    before=before,
                    after=after,
                    original_before=audit["original_loss"],
                    original_after=ca["original_loss"],
                    actual_joint_decrease=actual,
                    rho=actual / predicted,
                    elapsed_s=time.perf_counter() - started,
                    BK_forward_calls=layer.forward_calls,
                    timing=candidate.timing,
                )
                old.write(tpath / "decision.json", rec)
                print(
                    "CANDIDATE",
                    index,
                    trial,
                    old.jsonable(
                        dict(
                            status=rec["status"],
                            reasons=reject,
                            original=ca["original_loss"],
                            metrics=after,
                        )
                    ),
                    flush=True,
                )
                if reject:
                    snapshot.restore()
                    del candidate, cn
                    gc.collect()
                    if dynamic >= 3:
                        break
                    continue
                weight = trial_weight
                step_limit = radius
                accepted = True
                prepared = (candidate, cn)
                checkpoint = dict(
                    format=source["format"],
                    phase=4,
                    iteration=source["iteration"] + index,
                    continuation_update=index,
                    config=source["config"],
                    model_state=copy.deepcopy(problem.model.state_dict()),
                    optimizer_state=copy.deepcopy(optimizer.state_dict()),
                    row=dict(chi2=ca["original_loss"], objectives=after, initial=ca),
                    weight=weight,
                    step_norm=step_limit,
                    ordering_weights=layer.weights,
                    active_pairs=layer.active,
                    relative_gap=layer.relative_gap,
                    source_checkpoint=str(SOURCE / "final.pt"),
                    experimental=True,
                    historical_gradient_acceptance="unpassed_unchanged",
                )
                torch.save(checkpoint, tpath / "accepted.pt")
                torch.save(checkpoint, output / "last.pt")
                last_checkpoint = checkpoint
                history.append(dict(update=index, path=str(tpath), **rec))
                old.write(output / "history.json", history)
                progress(output, "running", history, BK_forward_calls=layer.forward_calls)
                del candidate, cn
                break
            if accepted or dynamic >= 3:
                break
        if not accepted:
            snapshot.restore()
            reason = "local_search_stalled_predictions_constraints_or_conflict"
            prepared = None
            break
        if goal(history[-1]["after"], layer):
            reason = "goals_met"
            break
    progress(
        output,
        "updates_finished",
        history,
        stop_reason=reason,
        BK_forward_calls=layer.forward_calls,
    )
    return prepared, history, last_checkpoint, weight, step_limit, reason


def plot_results(output, before, after, k):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    for i, (ax, y) in enumerate(zip(axes.flat, Y, strict=True)):
        ax.plot(k, before[i], ls="--", label="ec8bd20 source")
        ax.plot(k, after[i], label="final")
        low = min(before[i].min(), after[i].min())
        high = max(before[i].max(), after[i].max())
        ax.set_xscale("log")
        if low < 0:
            ax.set_yscale("symlog", linthresh=1e-12)
            ax.set_ylim(2 * low, 1.2 * high)
        else:
            ax.set_yscale("log")
        ax.set(title=f"Y={y:g}", xlabel="k [GeV]", ylabel="S(k,Y)")
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(output / "full_spectra_before_after.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, limits in zip(axes, [(2, 5), (5, 11)], strict=True):
        mask = (k >= limits[0]) & (k <= limits[1])
        for i, y, c in [(0, 0, "#111827"), (1, 2, "#2563eb"), (2, 4, "#dc2626")]:
            ax.plot(k[mask], before[i, mask], ls="--", color=c, label=f"Y{y} source")
            ax.plot(k[mask], after[i, mask], color=c, label=f"Y{y} final")
        ax.set(yscale="log", xlim=limits, xlabel="k [GeV]", ylabel="S(k,Y)")
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8, ncol=2)
    fig.savefig(output / "Y0_Y2_Y4_zoom.png", dpi=170)
    plt.close(fig)


def export_portable(output):
    target = old.ROOT / "results/phase4_y0_ordering"
    target.mkdir(parents=True, exist_ok=True)
    for f in output.rglob("*"):
        if f.is_file() and f.suffix in {".json", ".npz", ".log", ".csv", ".png", ".md", ".txt"}:
            t = target / f.relative_to(output)
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, t)


def run(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    old.write(
        output / "process.json", dict(pid=os.getpid(), status="starting", source_commit="ec8bd20")
    )
    if (output / "input_provenance.json").exists():
        raise FileExistsError("Run already exists; do not overwrite checkpoints or validation")
    problem, bk, _, metadata = old.setup()
    source = torch.load(SOURCE / "final.pt", map_location="cpu", weights_only=False)
    problem.model.load_state_dict(source["model_state"], strict=True)
    assert sum(p.numel() for p in problem.net.parameters()) == 15914
    assert float(problem.model.c2().detach()) == 0.6793682990014769
    assert float(problem.model.sigma0().detach()) == 80.0000004
    selection = preflight(problem, bk, source, output)
    layer = AnchoredLoss(bk, selection)
    optimizer = torch.optim.SGD(problem.net.parameters(), lr=1.0, momentum=0.9)
    optimizer.load_state_dict(source["optimizer_state"])
    metadata.update(
        source=str(SOURCE / "final.pt"),
        checkpoint_sha256=old.sha(SOURCE / "final.pt"),
        checkpoint_iteration=source["iteration"],
        source_commit="ec8bd20",
        active_pairs=selection["active_pairs"],
        mean_square_weight=1.0,
        original_loss_cap=2.2999,
        max_effective_updates=args.updates,
        run_in_background=True,
        validation="Only final candidate gets one 500000 forward",
    )
    old.write(output / "input_provenance.json", metadata)
    shutil.copy2(__file__, output / "executed_driver.py")
    progress(output, "running", [], preflight=selection)
    prepared, history, checkpoint, weight, step, stop = optimize(
        problem,
        layer,
        source,
        optimizer,
        output,
        args.updates,
        source["weight"],
        source["step_norm"],
    )
    # Independently test 1% only AFTER zero-margin ordering is restored, with a
    # still-live accepted graph. No fresh parent evolution is introduced.
    gap_record = dict(tested=False, reason="zero_margin_ordering_not_fully_restored")
    if prepared is not None:
        out, n = prepared
        m = metrics(out, layer)
        restored = all(m["ordering"][key(p)]["violations"] == 0 for p in layer.active)
        supports = {}
        contact = False
        reference = np.load(output / "source_spectra.npz")
        error = bk.k.new_tensor(abs(reference["spectrum100000"] - reference["spectrum500000"]))
        for p in layer.active:
            i, j = Y.index(p[0]), Y.index(p[1])
            s = out.full_spectra.detach()
            valid = (
                (bk.k >= 2)
                & (bk.k <= 11)
                & (s[i] > 1e-12 + 3 * error[i])
                & (s[j] > 1e-12 + 3 * error[j])
            )
            supports[key(p)] = valid
            ratio = s[j, valid] / s[i, valid]
            contact |= bool(((ratio >= 1) & (ratio < 1.01)).sum() >= 2)
        if restored and contact:
            branch = output / "relative_gap_1pct"
            branch.mkdir(exist_ok=False)
            snapshot = old.NetworkTransaction(problem.model, optimizer)
            torch.save(checkpoint, branch / "zero_margin_source.pt")
            layer.set_relative_gap(0.01, supports)
            gap_out = layer.compose(out.base_result, out.full_spectra)
            gp, gh, gcpoint, gw, gs, gstop = optimize(
                problem,
                layer,
                checkpoint,
                optimizer,
                branch,
                1,
                weight,
                step,
                prepared=(gap_out, n),
                branch=True,
            )
            gap_record = dict(
                tested=True,
                accepted_updates=len(gh),
                relative_gap=0.01,
                experimental=True,
                reason=gstop,
            )
            if gh:
                prepared = gp
                checkpoint = gcpoint
            else:
                snapshot.restore()
                prepared = None
                layer.set_relative_gap(0.0)
        elif restored:
            gap_record["reason"] = "no_reliable_one_percent_contact"
    old.write(output / "relative_gap_status.json", gap_record)
    del prepared
    gc.collect()
    torch.cuda.empty_cache()
    final = output / "final_500000"
    final.mkdir(exist_ok=False)
    old.write(output / "validation_started.json", dict(samples=500000, seed=7, once=True))
    bk.bk_config = replace(bk.bk_config, MCINTPOINTS=500000)
    with torch.no_grad():
        n = problem.model(problem.r)
        out = layer(n)
    audit = old.initial_audit(problem)
    final_metrics = save_state(final, problem, out, n, audit, layer)
    from src.validation import validate_structure

    structure = validate_structure(
        problem.net,
        source["config"]["evaluation"]["radial_points"],
        gamma_cap=source["config"]["physics"]["gamma_max"],
    )
    assert audit["passed"] and audit["chi2_cap_pass"] and structure["passed"]
    assert structure["gamma_conditions_pass"]
    for field in ["raw_c2", "raw_sigma0", "c2_range", "sigma0_range"]:
        assert torch.equal(problem.model.state_dict()[field].cpu(), source["model_state"][field])
    checkpoint = dict(
        checkpoint,
        model_state=copy.deepcopy(problem.model.state_dict()),
        optimizer_state=copy.deepcopy(optimizer.state_dict()),
        N0=n.detach().cpu(),
        r=bk.r.cpu(),
        k=bk.k.cpu(),
        full_structure=structure,
        final_500000=final_metrics,
        ordering_definition="max+Top32+full-window MSE",
        original_loss_cap=2.2999,
        ordering_window=WINDOW,
    )
    torch.save(checkpoint, output / "final.pt")
    reference = np.load(output / "source_spectra.npz")
    plot_results(
        output,
        reference["spectrum500000"],
        out.full_spectra.detach().cpu().numpy(),
        bk.k.cpu().numpy(),
    )
    old.write(output / "final_full_structure.json", structure)
    progress(
        output,
        "complete_experimental",
        history,
        stop_reason=stop,
        BK_forward_calls=layer.forward_calls,
        final_500000=final_metrics,
        gap_experiment=gap_record,
    )
    with (output / "RUN_REPORT.md").open("a") as f:
        f.write("\nFinal 500000 validation completed. See final_500000/objectives.json.\n")
    old.write(output / "process.json", dict(pid=os.getpid(), status="finished"))
    export_portable(output)
    print("COMPLETE", len(history), layer.forward_calls, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--updates", type=int, default=10)
    args = parser.parse_args()
    try:
        run(args)
    except Exception:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "failure.txt").write_text(traceback.format_exc())
        old.write(args.output / "status.json", dict(status="failed", error=traceback.format_exc()))
        raise
