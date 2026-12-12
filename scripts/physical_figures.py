"""Figures from actual accepted updates only. The plotting stage has no solver access."""

import csv

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from multi_analysis import series
from physical_amplitude import CONFIGS, ROOT, START, P, read
from physical_protocols import entries

DATA = P / "analysis"
OUT = DATA / "figures"
COLORS = {"A": "#144a7e", "B": "#ba4720", "start": "#505967", "selected": "#0b776b"}
LABELS = {"A": "A · logits", "B": "B · amplitude", "start": "Step 23", "selected": "Continuation"}


def save(fig, name, title):
    fig.suptitle(title, fontsize=14, fontweight="normal")
    for ax in fig.axes:
        ax.grid(alpha=0.17)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="best", fontsize=8, frameon=False)
    fig.savefig(OUT / (name + ".png"), dpi=165, facecolor="white")
    plt.close(fig)


def comparison():
    rows = list(csv.DictReader((DATA / "steps.csv").open()))
    fig, axs = plt.subplots(3, 3, figsize=(12, 9.3), layout="constrained", sharey="row")
    for j, (suffix, title) in enumerate(
        [
            ("", "Common absolute cap"),
            ("_relative", "Absolute and relative caps"),
            ("_adaptive", "Independent trust radii"),
        ]
    ):
        for metric in ("A", "B"):
            a = [r for r in rows if r["branch"] == metric + suffix]
            if not a:
                continue
            gain = np.cumsum([0.0] + [float(r["actual"]) for r in a])
            for h, (key, xlabel) in enumerate(
                [
                    (None, "Accepted updates"),
                    ("completed_stage_seconds", "Measured work [ks]"),
                    ("delta_N_L2", "Cumulative ‖ΔN₀‖₂ × 10⁴"),
                ]
            ):
                x = (
                    np.arange(len(gain))
                    if key is None
                    else np.cumsum([0.0] + [float(r[key]) for r in a]) * (0.001 if h == 1 else 1e4)
                )
                ax = axs[j, h]
                ax.plot(
                    x,
                    1000 * gain,
                    "o-",
                    ms=4,
                    color=COLORS[metric],
                    label=LABELS[metric] if h == 0 else None,
                )
                ax.set_xlabel(xlabel)
                if h == 0:
                    ax.set_ylabel(title + "\nDecrease in J × 10³")
                if h == 0:
                    ax.set_xticks(x)
    save(
        fig,
        "comparison",
        "Step 23   ·   100k, seed 7   ·   includes completed rejected trials",
    )


def endpoints():
    paths = {"start": START}
    for b in ("A", "B", "selected"):
        if entries(b):
            paths[b] = ROOT / entries(b)[-1]["source"]
    return paths


def spectral():
    fig, axs = plt.subplots(3, 2, figsize=(12, 9.5), layout="constrained")
    for b, p in endpoints().items():
        for col, (mc, seed) in enumerate(CONFIGS[:2]):
            rows = series(p, mc, seed, "Gauss40")["by_y"]
            for i, (key, ylabel) in enumerate(
                [
                    ("negative_points", "Negative samples"),
                    ("minimum", "Minimum × 10⁴"),
                    ("slope_max", "Signed strict residual"),
                ]
            ):
                ax = axs[i, col]
                x = np.array([r["y"] for r in rows])
                mask = x >= 1.8 if i < 2 else x <= 1.4
                y = np.array([r[key] for r in rows]) * (1e4 if i == 1 else 1.0)
                ax.plot(
                    x[mask],
                    y[mask],
                    marker=".",
                    color=COLORS[b],
                    label=LABELS[b] if not i else None,
                )
                ax.set(xticks=x[mask], ylabel=ylabel, xlabel="Y")
                if i == 0:
                    ax.set_title(f"MC {mc:,} · seed {seed}")
                if i == 2:
                    ax.set_yscale("symlog", linthresh=0.01)
    save(
        fig,
        "spectral",
        "Gauss40 audit   ·   positivity at high Y and independent shape recovery at low Y",
    )


def radial():
    fig, axs = plt.subplots(5, 2, figsize=(12, 12), layout="constrained", sharex=True)
    for col, b in enumerate(("A", "B")):
        for record in entries(b):
            x = np.load(
                DATA / b / "radial_attribution" / f"step_{record['index']:02d}" / "radial.npz"
            )
            for i, (label, v) in enumerate(
                [
                    ("N₀", x["N_before"]),
                    ("−∂J/∂N₀", -x["G"]),
                    ("ΔN₀", x["delta"]),
                    ("Δγ", x["delta_gamma"]),
                    ("G ΔN₀", x["contribution"]),
                ]
            ):
                ax = axs[i, col]
                ax.semilogx(x["r"], v, label=f"Step {record['index']}" if i == 2 else None, lw=1.2)
                ax.set(ylabel=label, xlim=(x["r"].min(), x["r"].max()))
                if i == 0:
                    ax.set_title(LABELS[b])
                    ax.set_yscale("log")
                if i == 4:
                    ax.set_xlabel("r [GeV⁻¹]")
        for ax in axs[:, col]:
            ax.axvspan(1, 4, alpha=0.17, color="#dfb23c")
    save(
        fig,
        "radial",
        "Physical and logit metrics   ·   actual updates and signed first-order contributions",
    )


def gamma():
    fig, axs = plt.subplots(3, 2, figsize=(12, 9), layout="constrained")
    for col, b in enumerate(("A", "B")):
        d = DATA / b / "gamma/step_24"
        rows = list(csv.DictReader((d / "active.csv").open()))
        for i, key in enumerate(("dual_scaled", "dual_p")):
            ax = axs[i, col]
            ax.scatter(
                [float(a["r"]) for a in rows],
                [float(a[key]) for a in rows],
                s=9,
                alpha=0.7,
                c=COLORS[b],
            )
            ax.set(
                xscale="log", yscale="log", ylabel=["Scaled multiplier", "Original multiplier"][i]
            )
            if i == 0:
                ax.set_title(LABELS[b])
        x = np.load(d / "profile.npz")
        ax = axs[2, col]
        for name, label in (
            ("linear_prime_raw", "Raw"),
            ("linear_prime_projected", "QP"),
            ("prime_delta", "Actual"),
        ):
            ax.semilogx(x["r"], x[name], label=label, lw=1.0)
        ax.set(yscale="symlog", ylabel="Δγ′", xlabel="r [GeV⁻¹]")
        ax.set_yscale("symlog", linthresh=1e-7)
        for ax in axs[:, col]:
            ax.set_xlim(1e-5, 15)
            for lo, hi in [(0.020, 0.025), (1.0, 1.51)]:
                ax.axvspan(lo, hi, color="#e1a11a", alpha=0.28)
    save(fig, "gamma", "Active γ′ constraints   ·   first direction at the identical step-23 state")


def long_plot():
    fig, axs = plt.subplots(2, 2, figsize=(12, 6.8), layout="constrained", sharex=True)
    for col, seed in enumerate((7, 59)):
        for b, p in endpoints().items():
            name = "step_23" if b == "start" else b + "_" + str(entries(b)[-1]["index"])
            file = P / "long_rapidity_validation" / f"{name}_seed{seed}.json"
            if not file.exists():
                continue
            rows = read(ROOT / read(file)["source"] / "audit.json")["Gauss40"]["rows"]
            for i, key in enumerate(("negative", "strict")):
                a = axs[i, col]
                a.plot(
                    [r["y"] for r in rows],
                    [r[key] for r in rows],
                    ".-",
                    ms=4,
                    color=COLORS[b],
                    label=LABELS[b] if i == 0 else None,
                )
                a.set_ylabel(["Negative samples", "Strict failures"][i])
                if not i:
                    a.set_title(f"500k · seed {seed}")
                else:
                    a.set_xlabel("Y")
                a.set_xlim(0, 4)
    save(
        fig, "long", "Gauss40   ·   zoom on 0 ≤ Y ≤ 4   ·   full 51-slice audits stored separately"
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    comparison()
    spectral()
    radial()
    gamma()
    long_plot()
