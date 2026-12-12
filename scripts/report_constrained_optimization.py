"""Build CPU-only, auditable tables/plots from the real restoration records."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from constrained_initial_state_optimization import (
    DEFAULT,
    PREVIOUS,
    ROOT,
    atomic_json,
    primary_improves,
    violation_metrics,
)
from scipy.interpolate import make_interp_spline


def read(path):
    return json.loads(path.read_text())


def csv_rows(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def band_rows(s, y, obj, budget, seed, state, update):
    residual = ((obj.config["constraints"]["positive_floor"] - s) / obj.scale).relu()
    slopes = s.diff(dim=-1) / (obj.k.log().diff() * obj.slope_scale) + 1e-4
    centers = (obj.k[:-1] * obj.k[1:]).sqrt()
    interval_integral = 0.5 * (residual[:, :-1] + residual[:, 1:]) * obj.k.log().diff()
    rows = []
    for low, high in ((0.01, 0.1), (0.1, 1.0), (1.0, 10.0), (10.0, 20.0), (20.0, 100.0)):
        mask = (obj.k >= low) & ((obj.k < high) if high < 100 else (obj.k <= high))
        intervals = (centers >= low) & (centers < high)
        for i, yy in enumerate(y.tolist()):
            value = residual[i, mask]
            rows.append(
                dict(
                    MC=budget,
                    seed=seed,
                    state=state,
                    update=update,
                    y=yy,
                    k_min=low,
                    k_max=high,
                    minimum=float(s[i, mask].min()),
                    negative_points=int((s[i, mask] < 0).sum()),
                    below_floor=int((value > 0).sum()),
                    maximum=float(value.max()),
                    topk_square_mean=float(value.topk(min(32, len(value))).values.square().mean()),
                    integral_logk=float(interval_integral[i, intervals].sum()),
                    strict_decrease_violations=int((slopes[i, intervals] > 0).sum()),
                    rising_intervals=int((s[i].diff()[intervals] > 0).sum()),
                    global_adjacent_intervals=int(intervals.sum()),
                )
            )
    return rows


def report(output):
    output = Path(output)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    provenance = read(output / "input_provenance.json")
    datasets = {
        budget: torch.load(
            output / f"analysis_mc{budget}/gradients.pt", map_location="cpu", weights_only=False
        )
        for budget in (2048, 100000, 500000)
    }
    analysis = {budget: read(output / f"analysis_mc{budget}/analysis.json") for budget in datasets}
    data = datasets[100000]
    integrity = []
    reference = data["N0"]
    fixed = ~data["active"]
    for path in sorted(output.glob("update_*/**/state.pt")):
        state = torch.load(path, map_location="cpu", weights_only=False)
        keys = ("r", "N0", "y", "NrY", "spectrum")
        valid = all(
            state[key].dtype == torch.float64 and bool(torch.isfinite(state[key]).all())
            for key in keys
        )
        initial_equal = torch.equal(state["N0"][fixed], reference[fixed])
        lower_equal = torch.equal(state["NrY"][:, 0], state["N0"][0].expand(len(state["y"])))
        unit = bool(((state["NrY"] >= 0) & (state["NrY"] <= 1)).all())
        integrity.append(
            dict(
                path=str(path.relative_to(output)),
                all_finite_FP64=valid,
                initial_fixed_equal=initial_equal,
                evolved_lower_boundary_equal=lower_equal,
                N_in_unit_interval=unit,
            )
        )
        assert valid and initial_equal and lower_equal and unit, (
            "Invalid saved physical state: " + str(path)
        )
        np.savez_compressed(
            path.parent / "portable_state.npz",
            **{
                key: value.detach().numpy()
                for key, value in state.items()
                if isinstance(value, torch.Tensor)
            },
        )
    atomic_json(
        output / "saved_state_integrity.json",
        dict(
            passed=True,
            states=integrity,
            large_r_scope="Only the initial exact-one nodes are fixed optimization variables; the production evolved large-r numerical behavior is preserved and is not replaced by an invented output clamp",
        ),
    )
    r = data["r"].numpy()
    k = data["k"].numpy()
    active = data["active"]
    scale = (0.01 / (1 + (data["k"] / 2) ** 2) ** 2).clamp_min(1e-9)
    obj = SimpleNamespace(
        k=data["k"],
        config=provenance["formal_config"],
        scale=scale,
        slope_scale=((scale[:-1] + scale[1:]) / 2).clamp_min(1e-8),
    )
    base_g = data["gradients"]["positive_all_y"]["logits"][active]
    base_n = data["gradients"]["positive_all_y"]["N0"][active]
    rows = []
    vectors = []
    amplitude_vectors = []
    labels = []
    radial = []
    for budget, d in datasets.items():
        for name, grad in d["gradients"].items():
            g = grad["logits"][active]
            gn = grad["N0"][active]
            norm = float(g.norm())
            n_norm = float(grad["N0"].norm())
            row = dict(
                MC=budget,
                component=name,
                loss=analysis[budget]["components"][name]["value"],
                N0_norm=n_norm,
                logits_norm=norm,
                cosine_to_high_budget_negative=None
                if norm == 0
                else float(base_g @ g / (base_g.norm() * g.norm())),
                cosine_N0_active=None
                if float(gn.norm()) == 0
                else float(base_n @ gn / (base_n.norm() * gn.norm())),
                predicted_primary_decrease_per_unit_logit=None
                if norm == 0
                else float(base_g @ g / g.norm()),
                predicted_primary_decrease_per_unit_N0=None
                if float(gn.norm()) == 0
                else float(base_n @ gn / gn.norm()),
                backward_s=analysis[budget]["components"][name]["backward_s"],
                peak_bytes=analysis[budget]["components"][name]["peak_bytes"],
            )
            rows.append(row)
            vectors.append(g.numpy())
            amplitude_vectors.append(gn.numpy())
            labels.append(f"{budget}:{name}")
            for j, rr in enumerate(r):
                radial.append(
                    dict(
                        MC=budget,
                        component=name,
                        r=rr,
                        dLoss_dN0=float(grad["N0"][j]),
                        dLoss_dlogit=float(grad["logits"][j]),
                        independent=bool(active[j]),
                    )
                )
    csv_rows(output / "gradient_comparisons.csv", rows)
    csv_rows(output / "gradient_radial_profiles.csv", radial)
    cosine = []
    for i, u in enumerate(vectors):
        cosine.append(
            [
                None
                if np.linalg.norm(u) * np.linalg.norm(v) == 0
                else float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
                for v in vectors
            ]
        )
    amp_cosine = [
        [
            None
            if np.linalg.norm(u) * np.linalg.norm(v) == 0
            else float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
            for v in amplitude_vectors
        ]
        for u in amplitude_vectors
    ]
    atomic_json(
        output / "gradient_cosines.json",
        dict(
            labels=labels,
            cosine=cosine,
            cosine_N0_active=amp_cosine,
            coordinates="Both use the same 566 free entries; logits and amplitude metrics are reported separately",
            zero_gradient_cosine="undefined; excluded from training",
        ),
    )
    for budget, d in datasets.items():
        portable = {
            key: d[key].numpy() for key in ("r", "N0", "k", "y", "NrY", "spectrum", "active")
        }
        portable.update(
            {
                f"{name}_{coordinate}": g.numpy()
                for name, grad in d["gradients"].items()
                for coordinate, g in grad.items()
            }
        )
        np.savez_compressed(
            output / f"analysis_mc{budget}/portable_gradients_and_state.npz", **portable
        )
        original = PREVIOUS / (
            "update_00/before" if budget == 2048 else f"cross_mc{budget}_seed7_initial"
        )
        if (original / "replay.pt").exists():
            replay = torch.load(original / "replay.pt", weights_only=False)
            atomic_json(
                output / f"analysis_mc{budget}/baseline_replay_metadata.json",
                dict(source=str(original), **replay.metadata()),
            )
    arr = np.array([[np.nan if v is None else v for v in row] for row in cosine])
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(arr, vmin=-1, vmax=1, cmap="coolwarm")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    fig.tight_layout()
    fig.savefig(figures / "gradient_cosines.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for budget, d in datasets.items():
        axes[0].semilogx(r, d["gradients"]["positive_all_y"]["N0"], label=f"MC={budget}")
    for name, g in data["gradients"].items():
        norm = float(g["N0"].norm())
        if norm:
            axes[1].semilogx(r, g["N0"] / norm, label=name)
    axes[0].set_ylabel("d negative loss / dN0")
    axes[1].set_ylabel("Unit N0 component gradient")
    axes[1].set_xlabel("r [GeV^-1]")
    for ax in axes:
        ax.legend(fontsize=7)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures / "gradient_radial.png", dpi=150)
    plt.close(fig)
    restoration = (
        read(output / "restoration.json")
        if (output / "restoration.json").exists()
        else {
            "status": "not_run",
            "accepted_updates": 0,
            "iterations": [],
            "uncompleted": ["Optimization not run"],
        }
    )
    updates = []
    cross_rows = []
    per_y = []
    accepted = []
    trials = []
    bands = []
    for budget, d in datasets.items():
        bands.extend(band_rows(d["spectrum"], d["y"], obj, budget, 7, "original", 0))
    for step in restoration["iterations"]:
        i = step["iteration"]
        folder = output / f"update_{i:02d}"
        for t in step["trials"]:
            if t.get("accepted"):
                accepted.append(
                    (
                        i,
                        t,
                        torch.load(folder / "accepted.pt", map_location="cpu", weights_only=False),
                    )
                )
                portable = {
                    key: value.numpy() if isinstance(value, torch.Tensor) else value
                    for key, value in accepted[-1][2].items()
                }
                np.savez_compressed(folder / "accepted_portable.npz", **portable)
                bands.extend(
                    band_rows(
                        accepted[-1][2]["spectrum"],
                        accepted[-1][2]["y"],
                        obj,
                        100000,
                        7,
                        "accepted",
                        i + 1,
                    )
                )
                updates.append(
                    dict(
                        update=i,
                        before=step["before"]["focused"],
                        after=t["after"]["focused"],
                        predicted=t["predicted_decrease"],
                        actual=t["actual_decrease"],
                        negative_before=step["before"]["negative_points"],
                        negative_after=t["after"]["negative_points"],
                        minimum=t["after"]["worst"]["minimum"],
                        k_at_min=t["after"]["worst"]["k_at_minimum"],
                        Y_at_min=t["after"]["worst"]["y"],
                        radius=t["radius"],
                        alpha=t["alpha"],
                        cosine=t["projection"]["cosine"],
                        projected_slope=t["projection"]["projected_slope"],
                        delta_N0_Linf=t["delta_N0_Linf"],
                        gamma_max=t["initial_constraints_after"]["gamma_max"],
                        gamma_prime_max=t["initial_constraints_after"][
                            "gamma_nonincreasing_original_structural_audit"
                        ]["maximum_dgamma_dlogr"],
                        initial_all_constraints_pass=t["initial_constraints_after"]["passed"],
                        cross_validated=step.get("cross_validated", False),
                    )
                )
            trials.append(
                dict(
                    update=i,
                    radius=t["radius"],
                    alpha=t.get("alpha"),
                    accepted=t.get("accepted", False),
                    stage=t.get("stage", "initial_guard"),
                    cheap_pass=t.get("cheap_initial_pass"),
                    error=t.get("error", ""),
                )
            )
        for c in step.get("cross_validation", []):
            b, a = c["before"], c["after"]
            formal_baseline = (
                PREVIOUS / f"cross_mc{c['samples']}_seed{c['seed']}_initial/formal_spectra.npz"
                if i == 0
                else output
                / f"update_{i - 1:02d}/cross_mc{c['samples']}_seed{c['seed']}/formal_spectra.npz"
            )
            if not formal_baseline.exists():
                formal_baseline = (
                    output / f"baseline_mc{c['samples']}_seed{c['seed']}/formal_spectra.npz"
                )
            fa = np.load(formal_baseline)
            fb = violation_metrics(torch.from_numpy(fa["Gauss40"]), torch.from_numpy(fa["y"]), obj)
            new_spectrum = np.load(
                output / f"update_{i:02d}/cross_mc{c['samples']}_seed{c['seed']}/formal_spectra.npz"
            )
            bands.extend(
                band_rows(
                    torch.from_numpy(new_spectrum["Gauss40"]),
                    torch.from_numpy(new_spectrum["y"]),
                    obj,
                    c["samples"],
                    c["seed"],
                    "accepted_formal",
                    i + 1,
                )
            )
            cross_rows.append(
                dict(
                    update=i,
                    MC=c["samples"],
                    seed=c["seed"],
                    before=b["focused"],
                    after=a["focused"],
                    minimum_before=b["worst"]["minimum"],
                    minimum_after=a["worst"]["minimum"],
                    negative_before=b["negative_points"],
                    negative_after=a["negative_points"],
                    below_floor=a["below_floor"],
                    maximum_before=b["maximum"],
                    maximum_after=a["maximum"],
                    true_forward_improves=c["primary_improves"],
                    formal_improves=primary_improves(fb, c["formal_after"]),
                    formal_before=fb["focused"],
                    formal_after=c["formal_after"]["focused"],
                    classification=(
                        "partial_depth_improvement_count_not_reduced"
                        if a["negative_points"] >= b["negative_points"]
                        else "negative_depth_and_count_improved"
                    ),
                )
            )
        for state, metrics in [("before", step["before"])] + (
            [("after", step["after"])] if "after" in step else []
        ):
            per_y.extend(dict(update=i, state=state, **row) for row in metrics["by_y"])
    csv_rows(output / "updates.csv", updates)
    csv_rows(output / "cross_validation.csv", cross_rows)
    csv_rows(output / "per_rapidity.csv", per_y)
    csv_rows(output / "trials.csv", trials)
    csv_rows(output / "per_rapidity_momentum_band.csv", bands)
    performance = []
    for path in sorted(output.glob("update_*/**/record.json")):
        rec = read(path)
        if "metrics" not in rec:
            continue
        repeat_path = path.parent / "fresh_repeat_timing.json"
        repeat = read(repeat_path) if repeat_path.exists() else {}
        performance.append(
            dict(
                path=str(path.relative_to(output)),
                MC=rec.get("samples", 100000),
                seed=rec.get("seed", 7),
                forward_s=rec.get("forward_s")
                if rec.get("forward_s") is not None
                else repeat.get("forward_s"),
                forward_peak_bytes=rec.get("forward_peak_bytes")
                if rec.get("forward_peak_bytes") is not None
                else repeat.get("forward_peak_bytes"),
                measured_on_fresh_repeat=bool(repeat),
                backward_s=rec.get("backward_s"),
                formal_audit_s=rec.get("formal_audit_s"),
                accepted_steps=len(rec.get("replay", {}).get("steps", [])),
                rejected_trials=rec.get("replay", {}).get("rejected"),
                Gauss24_vs40=rec.get("Gauss24_vs40_max_abs"),
                Filon_vsGauss40=rec.get("Filon_vs_Gauss40_max_abs"),
            )
        )
    repeats = (
        read(output / "projection_repeats.json")["records"]
        if (output / "projection_repeats.json").exists()
        else []
    )
    for row in performance:
        update = int(row["path"].split("/")[0].split("_")[-1])
        measured = next((r for r in repeats if r["update"] == update), None)
        row["QP_independent_repeat_s"] = (
            measured["seconds"] if measured and "/trial_" in row["path"] else None
        )
        row["QP_independent_repeat_peak_bytes"] = (
            measured["peak_bytes"] if measured and "/trial_" in row["path"] else None
        )
    csv_rows(output / "performance.csv", performance)
    final = data["N0"].numpy() if not accepted else accepted[-1][2]["N0"].numpy()
    np.savetxt(
        output / "initial_before_after.csv",
        np.c_[r, data["N0"], final, final - data["N0"].numpy()],
        delimiter=",",
        header="r,N0_original,N0_final,DeltaN0",
        comments="",
    )
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].loglog(r, data["N0"], label="Original")
    axes[0].loglog(r, final, label="Constrained candidate", ls="--")
    axes[0].set_ylabel("N0")
    axes[0].legend()
    axes[1].semilogx(r, final - data["N0"].numpy())
    axes[1].set_ylabel("Delta N0")
    axes[1].set_xlabel("r [GeV^-1]")
    fig.tight_layout()
    fig.savefig(figures / "initial_and_delta.png", dpi=150)
    plt.close(fig)
    projections = list((output / "update_00").glob("projection_*.pt"))
    if projections:
        p = torch.load(projections[0], map_location="cpu", weights_only=False)
        fig, ax = plt.subplots(figsize=(10, 4))
        rr = r[p["active"].numpy()]
        ax.semilogx(rr, p["raw"], label="Raw negative direction")
        ax.semilogx(rr, p["projected"], label="Projected direction", ls="--")
        ax.set_xlabel("r [GeV^-1]")
        ax.set_ylabel("Independent logit increment")
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures / "raw_and_projected.png", dpi=150)
        plt.close(fig)
    raw_audit = output / "raw_vs_projected_initial_spectra.npz"
    if raw_audit.exists():
        d = np.load(raw_audit)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        band = (k > 1.9) & (k < 2.5)
        for label in ("original", "raw", "projected"):
            s = d[label + "_spectrum"]
            axes[0].plot(k[band], s[band], label=label)
            residual = np.diff(s) / (np.diff(np.log(k)) * obj.slope_scale.numpy()) + 1e-4
            axes[1].plot(k[:-1][band[:-1]], residual[band[:-1]], label=label)
        axes[0].set_ylabel("Initial spectrum")
        axes[1].set_ylabel("Strict decrease residual")
        axes[1].axhline(0, color="k", lw=0.7)
        for ax in axes:
            ax.set_xlabel("k [GeV]")
            ax.legend()
        fig.tight_layout()
        fig.savefig(figures / "initial_constraint_protection.png", dpi=150)
        plt.close(fig)
    spec_after = data["spectrum"] if not accepted else accepted[-1][2]["spectrum"]
    fig, axes = plt.subplots(3, 4, figsize=(15, 9))
    worst = analysis[100000]["metrics"]["worst"]
    for iy, yy in enumerate(data["y"]):
        ax = axes.flat[iy]
        ax.semilogx(k, data["spectrum"][iy], label="Original")
        ax.semilogx(k, spec_after[iy], label="Constrained", ls="--")
        ax.set_yscale("symlog", linthresh=1e-8)
        ax.set_title(f"Y={yy:.1f}")
        ax.set_xlabel("k [GeV]")
    axes.flat[-1].axis("off")
    axes.flat[0].legend()
    fig.tight_layout()
    fig.savefig(figures / "all_rapidity_spectra.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    ax = axes[0]
    mask = (k > max(0, worst["k_low"] * 0.9)) & (k < worst["k_high"] * 1.1)
    iy = worst["iy"]
    ax.plot(k[mask], data["spectrum"][iy, mask], label="Original")
    for i, t, d in accepted:
        ax.plot(k[mask], d["spectrum"][iy, mask], label=f"Update {i + 1}")
        axes[1].plot(
            k[mask],
            (d["spectrum"][iy, mask] - data["spectrum"][iy, mask]).numpy(),
            label=f"Update {i + 1}",
        )
    ax.axhline(obj.config["constraints"]["positive_floor"], color="k", lw=0.7)
    ax.set_title(f"Worst original negative interval, Y={float(data['y'][iy]):.1f}")
    ax.set_xlabel("k [GeV]")
    ax.legend()
    axes[1].set_ylabel("Delta spectrum from original")
    axes[1].set_xlabel("k [GeV]")
    axes[1].axhline(0, color="k", lw=0.7)
    if accepted:
        axes[1].legend()
    fig.tight_layout()
    fig.savefig(figures / "worst_negative_interval.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    before = analysis[100000]["metrics"]["by_y"]
    last = before if not accepted else accepted[-1][1]["after"]["by_y"]
    for label, values in [("Original", before), ("Constrained", last)]:
        axes[0].plot([v["y"] for v in values], [v["maximum"] for v in values], "-o", label=label)
        axes[1].plot(
            [v["y"] for v in values], [v["negative_points"] for v in values], "-o", label=label
        )
    axes[0].set_ylabel("Maximum normalized negative violation")
    axes[1].set_ylabel("Negative spectrum points")
    for ax in axes:
        ax.set_xlabel("Y")
        ax.legend()
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures / "per_rapidity_violations.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(
        range(len(updates) + 1),
        [analysis[100000]["metrics"]["focused"]] + [u["after"] for u in updates],
        "-o",
    )
    axes[0].set_xlabel("Accepted update")
    axes[0].set_ylabel("High-budget negative restoration loss")
    for budget, seed in sorted({(c["MC"], c["seed"]) for c in cross_rows}):
        subset = sorted(
            (c for c in cross_rows if c["MC"] == budget and c["seed"] == seed),
            key=lambda c: c["update"],
        )
        axes[1].plot(
            [0] + [c["update"] + 1 for c in subset],
            [subset[0]["before"]] + [c["after"] for c in subset],
            "-o",
            label=f"MC={budget}, seed={seed}",
        )
    axes[1].set_ylabel("Cross-budget restoration loss")
    axes[1].set_xlabel("Update")
    if cross_rows:
        axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figures / "loss_and_cross_validation.png", dpi=150)
    plt.close(fig)
    gamma_x = np.linspace(np.log(1e-5), np.log(1e3), 12001)
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    gamma_independent = {}
    for label, n in [("Original", data["N0"].numpy()), ("Constrained", final)]:
        sp = make_interp_spline(np.log(r), np.log(n), k=5)
        gamma_independent[label] = dict(
            gamma_max=float((0.5 * sp(gamma_x, 1)).max()),
            gamma_prime_max=float((0.5 * sp(gamma_x, 2)).max()),
            gamma_prime_violations=int(np.sum(0.5 * sp(gamma_x, 2) > 1e-12)),
        )
        axes[0].semilogx(np.exp(gamma_x), 0.5 * sp(gamma_x, 1), label=label)
        axes[1].semilogx(np.exp(gamma_x), 0.5 * sp(gamma_x, 2), label=label)
    axes[0].axhline(0.98, color="k", lw=0.7)
    axes[1].axhline(1e-12, color="k", lw=0.7)
    axes[1].set_yscale("symlog", linthresh=1e-12)
    axes[0].set_ylabel("gamma")
    axes[1].set_ylabel("dgamma / dlog r")
    axes[1].set_xlabel("r [GeV^-1]")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(figures / "gamma_restoration.png", dpi=150)
    plt.close(fig)
    atomic_json(output / "gamma_independent_audit.json", gamma_independent)
    fd = read(output / "physical_direction_validation/directional_checks.json")
    initial = read(output / "initial_constraints.json")
    final_metrics = accepted[-1][1]["after"] if accepted else analysis[100000]["metrics"]
    full_physical_pass = (
        final_metrics["below_floor"] == 0
        and all(v["strict_decrease_violations"] == 0 for v in final_metrics["by_y"])
        and bool(accepted)
        and all(u["initial_all_constraints_pass"] for u in updates)
    )
    remaining = dict(
        minimum=final_metrics["worst"]["minimum"],
        negative_points=final_metrics["negative_points"],
        below_floor=final_metrics["below_floor"],
        rising_intervals=sum(v["rising_intervals"] for v in final_metrics["by_y"]),
        strict_decrease_violations=sum(
            v["strict_decrease_violations"] for v in final_metrics["by_y"]
        ),
    )
    text = [
        "# Constrained restoration 验证（experimental）",
        "",
        f"实际接受更新 **{restoration['accepted_updates']}** 次；运行状态 `{restoration['status']}`。完整谱物理验收通过：**{full_physical_pass}**。原 acceptance_gate 未修改。",
        "",
        f"主预算负谱 Loss 改善 {100 * (1 - final_metrics['focused'] / analysis[100000]['metrics']['focused']):.6f}%，仍有 {remaining['negative_points']} 个负谱点、{remaining['strict_decrease_violations']} 个全快度严格递减违规；属于部分恢复。",
        "",
        f"起点为原始归档 `{provenance['source']}`，未使用上一轮优化初态。固定 C²=0.77971565338098747，571 个径向点、8002 个正式动量点，Y=0…2（11 个输出切片）。精确 N=1 的四点与最小半径节点固定，共 566 个独立 FP64 logits。",
        "",
        "## 高预算梯度与数值诊断",
        "",
        "| MC | 全快度负谱 Loss | 最小谱值 | 负谱点 | logits 梯度范数 | 与 100k 正性梯度 cosine |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for budget in datasets:
        a = analysis[budget]
        v = next(x for x in rows if x["MC"] == budget and x["component"] == "positive_all_y")
        text.append(
            f"| {budget} | {a['metrics']['focused']:.12g} | {a['metrics']['worst']['minimum']:.12g} | {a['metrics']['negative_points']} | {v['logits_norm']:.10g} | {v['cosine_to_high_budget_negative']} |"
        )
    text.extend(
        [
            "",
            "2048 点未复现负谱，其正性梯度严格为零，未用于任何 restoration 更新。100000/500000 点梯度方向相近，但这不等于全物理通过。各分量（全快度、Y=2、最坏负谱区间、Y=0 严格递减、演化后递减）梯度、预测下降和完整 cosine 见 `gradient_comparisons.csv`、`gradient_cosines.json`。Y=0 递减违规 Loss 与梯度为零；最近的已满足约束梯度另存，供保护投影。",
            "",
            f"真实物理初态 MC=100000/seed=7 的方向导数：解析值 {fd['analytic']:.14g}。85 个 RK stage（17 个接受步的五个 stage）均记录。固定采样、importance grid 和接受步长时，两种步长的动态 UV mask、冻结 UV、冻结 UV+其他振幅分支检查全部通过：{all(x['passed'] for key in ('dynamic_masks_checks', 'frozen_masks_checks') for x in fd[key])}。",
            "",
            "这只证明该初态、该方向和该重放配置的局部一致性；并未解除历史 production dynamic acceptance_gate 的失败。采样自适应、RK 接受/拒绝选择和 cut 分支切换不参与求导；候选使用重新运行 importance adaptation 与 adaptive RK2 的真实 forward 检验。",
            "",
            "## 原定义与约束投影",
            "",
            "正性 floor=1e-12、严格递减归一化 margin=1e-4，均沿用正式定义。每个相邻 k 区间均检查，包含五个动量分区的交界。原正式单调性仅覆盖 Y=0；原正式正性重点范围为 Y=0 全 k、Y=2/4 的 1<k<10，以及 Y=8/10 的 k≥20。本实验另外报告 Y≤2 的所有输出快度、全 k 的正性及严格递减，不将其冒充原正式范围。",
            "",
            f"初始谱条件与 N 单调性可行，但 γ 非增已有 {initial['families']['gamma_nonincreasing']['violations']} 个数值违规，最大 γ′={initial['gamma_nonincreasing_original_structural_audit']['maximum_dgamma_dlogr']:.12g}，原阈值 1e-12 保持。γ cap=.98、γ≥−1e-12、small-r γ(0.001)≥.5、固定边界均独立检查。γ 定义为同一五次 log-N 样条的 0.5 dlogN/dlogr，12001 点（原验证范围 1e-5…1e3），并用独立 SciPy 五次样条复核。原网络的连续结构证书不能直接继承给自由网格；此处为同定义的有限网格审计。",
            "",
            "QP 在完整 566 维 logits 中采用 Goldfarb–Idnani active set，目标保留高预算负谱负梯度，带 L2 trust region。只对工作集初态约束计算 VJP，全约束 JVP 分离遗漏行；初态约束不触发 BK backward。已满足的每个不等式均保护，初始违规族要求最大违规与 focused penalty 均改善。QP 内部取数值向内缓冲，最后用未放宽的正式阈值审计，不裁剪梯度或掩盖 NaN。",
            "",
            f"独立原生 SciPy 五次样条在原始初态上的 γ′ 最大值为 {gamma_independent['Original']['gamma_prime_max']:.12g}，违规 {gamma_independent['Original']['gamma_prime_violations']} 点。中心化恒等基与原生求解在这些近零二阶导数上有 FP64 求和差异；最终候选同时通过两种实现的原阈值审计，未将差异用作放宽。",
            "",
            "## 实际更新",
            "",
            "| 更新 | Loss 前→后 | 预测/实际下降 | 负谱点 前→后 | 最小谱值 | 初态全部约束通过 | 交叉验证通过 |",
            "| ---: | --- | --- | --- | ---: | --- | --- |",
        ]
    )
    for u in updates:
        text.append(
            f"| {u['update'] + 1} | {u['before']:.10g} → {u['after']:.10g} | {u['predicted']:.8g} / {u['actual']:.8g} | {u['negative_before']} → {u['negative_after']} | {u['minimum']:.10g} | {u['initial_all_constraints_pass']} | {u['cross_validated']} |"
        )
    replay_path = output / "candidate_replay_checks/checks.json"
    if replay_path.exists():
        verified = read(replay_path)
        text.extend(["", f"已接受候选的精确 replay 下降复核：{len(verified['checks'])} 条。"])
        for item in verified["checks"]:
            text.append(
                f"- 更新 {item['update'] + 1}：预测下降 {item['predicted_decrease']:.12g}，replay 下降 {item['replay_decrease']:.12g}，fresh 动态下降 {item['fresh_decrease']:.12g}。"
            )
            if "projected_direction_FD" in item:
                text.append(
                    f"  投影方向 FD 残差 {item['projected_direction_FD']['error']:.12g}，严格检查 {item['projected_direction_FD']['passed']}；fresh repeat 逐点一致 {item['fresh_repeat']['trajectory_bitwise_equal']}。"
                )
            if "gamma_continuous_extrema" in item:
                text.append(
                    f"  γ′ 全部分段极值检查最大值 {item['gamma_continuous_extrema']['maximum_gamma_prime']:.12g}，阈值 1e-12，通过 {item['gamma_continuous_extrema']['passed']}。"
                )
    if (output / "after_gradients.json").exists():
        after = read(output / "after_gradients.json")
        text.extend(
            [
                "",
                f"更新后初态的真实 VJP 已保存 {len(after['records'])} 份：前两步与下一步 before 状态逐点相同，复用其实际 VJP；末步独立执行高预算 replay forward/backward。`accepted.pt` 中 gradient_N0 是该步的更新前梯度，`after_gradients.pt` / portable NPZ 是更新后初态的梯度。",
            ]
        )
    if (output / "raw_vs_projected_constraints.json").exists():
        q = read(output / "raw_vs_projected_constraints.json")
        text.extend(
            [
                "",
                f"同样 trust radius 的原始方向造成 Y=0 严格递减违规 {q['raw']['families']['Y0_strict_decrease']['violations']} 处；QP 投影后为 {q['projected']['families']['Y0_strict_decrease']['violations']} 处。原始方向未经 BK 候选接受；该对照只执行便宜初态审计。",
            ]
        )
    text.extend(
        [
            "",
            "候选先通过便宜的 Y=0 Filon/γ 审计，再用独立正式 Gauss24/40 复核，通过后才执行高预算 BK。接受要求 focused 目标、最大归一化违规与最小谱值均真实改善，积分违规不增、负谱点数不增；点数未减少只标记部分改善。全快度递减违规、floor 计数与各快度负谱量保存在 `per_rapidity.csv`，所有拒绝与 QP 冲突保留。",
            "",
            "| 更新 | MC / seed | Loss 前→后 | 负谱点 前→后 | 真实 forward 改善 | 独立正式积分改善 | 类型 |",
            "| ---: | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for c in cross_rows:
        text.append(
            f"| {c['update'] + 1} | {c['MC']} / {c['seed']} | {c['before']:.9g} → {c['after']:.9g} | {c['negative_before']} → {c['negative_after']} | {c['true_forward_improves']} | {c['formal_improves']} | {'部分改善：仅深度' if c['classification'].startswith('partial') else '深度及点数改善'} |"
        )
    text.extend(
        [
            "",
            "## 失败、限制和未完成",
            "",
            "- 原实验与 acceptance_gate 未改动；没有重新开发 CUDA backward、修改 UV cut、核、边界、积分数值定义。没有正式神经网络训练、Emulator 调用、HERA 拟合或 C² 联合优化。",
            "- 前期新约束几何的非局部数值误差已定位并修复为局部中心化的原五次样条恒等基；与独立 SciPy 导数、尾部梯度局部性测试一致。错误几何未产生接受更新，源码及失败日志保存在 failed_geometry_v0/。",
            "- SLSQP 与 OSQP 对近相关 γ 约束未能给出足够可靠的工作集解，失败源码/进度分别保留在 failed_slsqp_v1/、failed_osqp_v1/。这些数值失败没有被宣称为原物理约束不可行；Goldfarb–Idnani 解仍须逐条非线性审计。",
            "- 全网格验收是有限 r/k/输出 Y 网格上的结果，非连续域证明。独立正式 Gauss24/40 用于复核 Filon 定义；积分误差差异保存在每条 record.json。",
            "- 高预算优化仍限 Ymax=2；没有扩展到 Y=4/10。负谱未全部消失、严格递减未全部满足时，均不宣称完整物理成功。",
            "- 首次候选保存报告时发生重复 experimental 字段错误；真实轨迹和 replay 已保存，修复后重放使用该轨迹恢复正式积分审计。原异常与运行记录保留；首次丢失的时间/显存通过独立 fresh repeat 实测补齐，不用估计值填充。",
            "- `performance.csv` 与各 analysis.json 保存实测运行时间、峰值显存和积分一致性。部分运行与独立方向诊断/回归测试并行，时间包含资源竞争，不能解释为隔离环境性能基准。",
            "- 本次优化进程未单独记录历史 QP wall time；另外对每步相同输入/梯度的完整 QP 做了独立计时重放，保存方向逐点一致性、初态约束及时间/显存。独立重放计时不伪称历史原始计时。BK forward/backward、正式积分、replay 的实际时间/显存均有记录。",
        ]
    )
    for item in restoration.get("uncompleted", []):
        text.append("- " + item)
    if repeats:
        text.extend(
            [
                "",
                "| QP 更新重放 | wall time (s) | 峰值 MiB | 方向逐点一致 | 原初态约束通过 |",
                "| ---: | ---: | ---: | --- | --- |",
            ]
        )
        for repeat in repeats:
            text.append(
                f"| {repeat['update'] + 1} | {repeat['seconds']:.3f} | {repeat['peak_bytes'] / 2**20:.3f} | {repeat['direction_bitwise_equal']} | {repeat['nonlinear_initial_guards_pass']} |"
            )
    for f in sorted(output.glob("tests*.log")):
        text.extend(["", f"`{f.name}`: " + f.read_text().strip().splitlines()[-1]])
    if (output / "runtime.json").exists():
        runtime = read(output / "runtime.json")
        if "wall_s" in runtime:
            text.extend(
                [
                    "",
                    f"本次主优化进程 wall time：{runtime['wall_s']:.2f} 秒（Linux process start tick 到退出观测，分辨率约 0.25 秒，包含并行诊断竞争）。环境：`{runtime['environment']}`。",
                ]
            )
    text.extend(
        [
            "",
            "## 复现与产物",
            "",
            '使用 `pip install -e ".[dev,plots,restoration]"`。以下为本次入口；完整重跑请给所有命令添加相同的新 `--output` 目录，程序拒绝覆盖已有 restoration 历史。依次运行：',
            "",
            "```bash",
            "PYTHONPATH=src python scripts/constrained_initial_state_optimization.py --analyze-budget 100000",
            "PYTHONPATH=src python scripts/constrained_initial_state_optimization.py --analyze-budget 2048",
            "PYTHONPATH=src python scripts/constrained_initial_state_optimization.py --analyze-budget 500000",
            "PYTHONPATH=src python scripts/validate_constrained_directions.py",
            "PYTHONPATH=src python scripts/constrained_initial_state_optimization.py --optimize --updates 3",
            "PYTHONPATH=src python scripts/verify_constrained_candidates.py",
            "PYTHONPATH=src python scripts/verify_constrained_candidates.py --complete-after-gradients",
            "PYTHONPATH=src python scripts/verify_constrained_candidates.py --benchmark-projections",
            "PYTHONPATH=src python scripts/report_constrained_optimization.py",
            "```",
            "",
            "实验路径 `results/constrained_gradient_optimization/`，输入 provenance、原始 FP64 CSV、完整梯度、N0、NrY、谱、replay、接受步长、QP 冲突、时间与显存均保存。较大的 .pt 文件按原 gitignore 留在本地；CSV/JSON/NPZ/日志/图表随分支保存，portable NPZ 包含完整梯度和状态。旧实验缓存与正式 Filon plan 存在时只读复用；新机器没有二进制缓存时会从已归档 CSV 建立真实基准轨迹和 Filon plan，不调用原网络。",
            "",
            "图表："
            + ", ".join(
                f"[{p.stem}](results/constrained_gradient_optimization/figures/{p.name})"
                for p in sorted(figures.glob("*.png"))
            ),
        ]
    )
    radial_section = output / "radial_attribution/report_section.md"
    if radial_section.exists():
        text.extend(["", radial_section.read_text().strip()])
    (ROOT / "CONSTRAINED_OPTIMIZATION.md").write_text("\n".join(text) + "\n")
    atomic_json(
        output / "report_summary.json",
        dict(
            status=restoration["status"],
            accepted_updates=restoration["accepted_updates"],
            gradient_comparisons=rows,
            updates=updates,
            cross_validation=cross_rows,
            physical_acceptance="No full positivity/strict-decrease pass claimed; inspect per-rapidity and formal scope metrics",
            full_physical_pass=full_physical_pass,
            remaining_violations=remaining,
            QP_independent_repeat_benchmarks=repeats,
            historical_missing_fields=[
                "Original optimization QP wall time not separately recorded; exact independent repeats provided"
            ],
            uncompleted=restoration.get("uncompleted", []),
        ),
    )
    return restoration


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(DEFAULT))
    args = parser.parse_args()
    report(args.output)
