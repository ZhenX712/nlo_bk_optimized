"""Export compact comparisons from the unmodified per-candidate evidence."""

import csv
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from analyze_radial_restoration import stable_delta_gamma, write_csv
from multi_analysis import OUT, chain, series
from multi_rapidity import BASE, CONFIGS, M, atomic_json, event, read, rel, saved

METHODS = ("Filon", "Gauss24", "Gauss40")


def csv_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def overview(paths):
    runs = []
    rows = []
    bands = []
    for i, path in paths.items():
        for mc, seed in CONFIGS:
            folder = saved(path, mc, seed)
            rec = read(folder / "record.json")
            for method in METHODS:
                s = series(path, mc, seed, method)
                scope = dict(step=i, mc=mc, seed=seed, method=method)
                w = s["worst"]
                measures = [
                    "joint",
                    "low_shape",
                    "negative_points",
                    "below_floor",
                    "maximum",
                    "integral_logk",
                    "focused",
                    "formal_pass_observed",
                    "all_strict",
                    "all_positive",
                ]
                runs.append(
                    dict(
                        **scope,
                        **{k: s[k] for k in measures},
                        worst_Y=w["y"],
                        worst_k=w["k_at_minimum"],
                        worst_minimum=w["minimum"],
                        early_rising=s["by_y"][1]["rising_intervals"],
                        early_strict=s["by_y"][1]["strict_decrease_violations"],
                        early_max=s["by_y"][1]["slope_max"],
                        strict=sum(y["strict_decrease_violations"] for y in s["by_y"]),
                        forward_s=rec["forward_s"],
                        formal_s=rec["formal_audit_s"],
                        peak_bytes=rec["forward_peak_bytes"],
                        r_half=rec["original_formal_scope"]["saturation_radius_N_half"],
                    )
                )
                for a in s["by_y"]:
                    rows.append(dict(**scope, **{k: v for k, v in a.items() if k != "intervals"}))
                    for gap in a["intervals"]:
                        bands.append(dict(**scope, y=a["y"], **gap))
    for name, items in [("comparison", runs), ("slices", rows), ("negative_bands", bands)]:
        if items:
            write_csv(OUT / f"{name}.csv", items)


def timing_ledger(paths):
    attempts = []
    gradients = []
    totals = dict(
        forward=0.0, formal=0.0, qp=0.0, initial=0.0, VJP=0.0, cross_forward_plus_formal=0.0
    )
    gpu = []
    for f in sorted(M.rglob("record.json")):
        x = read(f)
        if "forward_s" not in x:
            continue
        totals["forward"] += x["forward_s"]
        totals["formal"] += x.get("formal_audit_s", 0.0)
        if (x["samples"], x["seed"]) != CONFIGS[0]:
            totals["cross_forward_plus_formal"] += x["forward_s"] + x.get("formal_audit_s", 0.0)
        gpu.append(x["forward_peak_bytes"])
    for f in sorted(M.glob("**/gradients/*.npz")):
        if ".tmp" in f.name:
            continue
        data = np.load(f)
        seconds = float(data["seconds"])
        totals["VJP"] += seconds
        peak = int(data["peak_bytes"]) if "peak_bytes" in data else None
        if peak:
            gpu.append(peak)
        gradients.append(
            dict(
                source=rel(f),
                seconds=seconds,
                peak_bytes=peak,
                value=float(data["value"]),
                N_norm=np.linalg.norm(data["N0"]),
                logit_norm=np.linalg.norm(data["logits"]),
            )
        )
    for f in sorted(M.rglob("proposal.json")):
        p = f.parent
        if p == BASE:
            continue
        a = read(f)
        val = read(p / "validation.json") if (p / "validation.json").exists() else {}
        if p in paths.values():
            status = "accepted"
        elif "metric" in p.parts:
            status = "diagnostic_only"
        elif (M / "rejected_updates" / (p.parent.name + "_" + p.name + ".json")).exists():
            status = "rejected"
        else:
            status = "provisional"
        qp = a.get("qp_s", a.get("seconds", 0.0))
        initial = a.get("audit_s", 0.0) + a.get("formal_initial", {}).get("seconds", 0.0)
        totals["qp"] += qp
        totals["initial"] += initial
        if "peak_bytes" in a:
            gpu.append(a["peak_bytes"])
        failures = [
            f"{key}/{name} {' '.join(check['reasons'])}"
            for key, c in val.get("checks", {}).items()
            for name, check in c["methods"].items()
            if not check["passed"]
        ]
        k = a.get("kkt", {})
        primary = val.get("checks", {}).get("100000_7", {})
        attempts.append(
            dict(
                source=rel(p),
                status=status,
                initial=a["passed"],
                configs=len(val.get("checks", {})),
                radius=a["radius"],
                occupancy=k.get("ratio"),
                predicted=a.get("predicted"),
                actual=primary.get("actual"),
                rho=primary.get("rho"),
                dimension=a["dimension"],
                active=k.get("active"),
                primal=k.get("primal"),
                dual=k.get("dual"),
                stationarity=k.get("stationarity"),
                complementarity=k.get("complementarity"),
                qp_s=qp,
                initial_s=initial,
                reason=" | ".join(failures) or a.get("error") or a.get("errors"),
            )
        )
    write_csv(OUT / "attempts.csv", attempts)
    write_csv(OUT / "vjp_times.csv", gradients)
    events = [json.loads(x) for x in (M / "performance/events.jsonl").read_text().splitlines()]
    for key in [
        "mechanism",
        "long_complete",
        "replay_for_vjp",
        "edge_prefix",
        "directional_audit",
        "metric_complete",
        "radial_gamma_diagnostics",
        "disk_verified",
    ]:
        data = [e for e in events if e["event"] == key]
        totals[key] = sum(x.get("seconds", x.get("forward_s", 0.0)) for x in data)
        gpu += [x.get("peak_bytes", x.get("forward_peak_bytes", 0)) for x in data]
    atomic_json(
        OUT / "time_summary.json",
        dict(
            seconds=totals,
            peak_bytes_max_single_process=max(gpu),
            overlap=True,
            elapsed_to_last_event=events[-1]["t"] - events[0]["t"],
        ),
    )


def evolution_figures(paths):
    idx = list(paths)
    dest = paths[idx[-1]]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained", sharex=True)
    for mc, seed in CONFIGS:
        seq = [series(p, mc, seed) for p in paths.values()]
        for ax, key in zip(axes.ravel(), ["joint", "negative_points", "low_shape", "early"]):
            y = [s[key] if key != "early" else s["by_y"][1]["rising_intervals"] for s in seq]
            ax.plot(idx, y, ".-", label=f"{mc // 1000}k / {seed}")
    for ax, label in zip(
        axes.ravel(),
        [
            "Joint positivity objective",
            "Negative points",
            "Shape penalty at Y=0.2",
            "Rising intervals at Y=0.2",
        ],
    ):
        ax.set_ylabel(label)
        ax.grid(alpha=0.18)
        ax.set_xticks(idx)
    for ax in axes[1]:
        ax.set_xlabel("Accepted step")
    axes[0, 0].legend(fontsize=8, ncols=2)
    fig.suptitle("Independent adaptive BK trajectories · Filon · MC / seed")
    fig.savefig(OUT / "joint_history.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for i in (13, idx[-1]):
        s = series(paths[i])["by_y"]
        y = [a["y"] for a in s]
        for ax, key in zip(
            axes.ravel(),
            ["minimum", "positivity", "rising_intervals", "strict_decrease_violations"],
        ):
            ax.plot(y, [a[key] for a in s], ".-", label=f"Step {i}")
    for ax, label in zip(
        axes.ravel(),
        [
            "Minimum spectrum",
            "Focused positivity",
            "Rising intervals",
            "Strict decrease violations",
        ],
    ):
        ax.set(xlabel="Y", ylabel=label)
        ax.legend()
        ax.grid(alpha=0.18)
    fig.savefig(OUT / "slices.png", dpi=160)
    plt.close(fig)
    k = np.load(saved(BASE, *CONFIGS[0]) / "formal_spectra.npz")["k"]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), layout="constrained")
    for i in (13, idx[-1]):
        data = np.load(saved(paths[i], *CONFIGS[0]) / "state.npz")
        for ax, j in zip(axes.ravel(), [1, *range(9, 16)]):
            ax.plot(k, data["spectrum"][j], label=f"Step {i}")
            ax.set(title=f"Y = {data['y'][j]:.1f}", xlabel="k [GeV]")
            if j == 1:
                mask = (k > 1.85) & (k < 2.16)
                ax.set(xlim=(1.85, 2.16))
            else:
                k0 = series(paths[i])["by_y"][j]["k_at_minimum"]
                if k0 > 5:
                    k0 = series(BASE)["by_y"][j]["k_at_minimum"]
                if k0 > 5:
                    k0 = 2.3
                ax.set(xlim=(k0 - 0.4, k0 + 0.6))
                mask = (k > k0 - 0.4) & (k < k0 + 0.6)
            a = data["spectrum"][j, mask]
            ax.update_datalim([[k[mask][0], a.min()], [k[mask][-1], a.max()]])
            if i == 13:
                ax._range_cache = [a.min(), a.max()]
            else:
                lower, upper = min(ax._range_cache[0], a.min()), max(ax._range_cache[1], a.max())
                pad = 0.1 * (upper - lower)
                ax.set_ylim(lower - pad, upper + pad)
                if j != 1:
                    ax.axhline(0, color=".3", lw=0.8)
                ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
                ax.grid(alpha=0.18)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Moving spectral minima and low-rapidity rise · 100k / 7 · Filon")
    fig.savefig(OUT / "spectra.png", dpi=165)
    plt.close(fig)
    z = np.load(BASE / "candidate.npz")
    r, b = z["r"], z["N_after"]
    g = np.load(BASE / "gradients/joint.npz")["N0"]
    final = np.load(dest / "candidate.npz")["N_after"]
    delta = final - b
    dg = stable_delta_gamma(r, b, final)
    fig, axes = plt.subplots(5, 1, figsize=(10, 10), sharex=True, layout="constrained")
    for ax, v, label in zip(
        axes,
        [b, -g, delta, dg, g * delta],
        ["Step 13 N₀", "−∂J₁₃/∂N₀", "Net ΔN₀", "Net Δγ", "G₁₃ ΔN₀"],
    ):
        ax.semilogx(r, v, color="#175375")
        ax.axvspan(1, 4, color="#efb041", alpha=0.2)
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    axes[0].set_yscale("log")
    axes[-1].set_xlabel("r [GeV⁻¹]")
    fig.suptitle(f"Steps 13 → {idx[-1]} · initial linear model and net changes")
    fig.savefig(OUT / "radial.png", dpi=170)
    plt.close(fig)
    np.savez_compressed(
        OUT / "net.npz",
        r=r,
        before=b,
        after=final,
        delta=delta,
        delta_gamma=dg,
        baseline_gradient=g,
        net_contribution=g * delta,
    )


if __name__ == "__main__":
    start = time.perf_counter()
    steps = chain()
    overview(steps)
    timing_ledger(steps)
    if len(steps) > 1:
        evolution_figures(steps)
    event("summarized", through=max(steps), seconds=time.perf_counter() - start)
