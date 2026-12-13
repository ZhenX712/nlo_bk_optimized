"""Figures generated solely from the archived diagnostics and accepted chain."""

import csv
from decimal import Decimal

import matplotlib
import numpy as np
from numerical_inputs import D, Q

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Q / "analysis"
COLORS = ["#165f75", "#db652f", "#007b55", "#964564"]


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def precision():
    cases = rows(D / "convergence.csv")
    pairs = rows(D / "pairs.csv")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    for i, order in enumerate(("24", "40")):
        sub = [r for r in cases if r["order"] == order]
        for j in sorted(set(r["j"] for r in sub)):
            bits = [80, 128, 256]
            err = [
                max(
                    float(Decimal(r["error_vs_64_256"]))
                    for r in sub
                    if r["bits"] == str(b) and r["j"] == j
                )
                for b in bits
            ]
            axs[0].semilogy(bits, err, alpha=0.2, color=COLORS[i], lw=0.9)
        worst = [max(float(r["error_vs_64_256"]) for r in sub if r["bits"] == str(b)) for b in bits]
        axs[0].semilogy(bits, worst, "o-", color=COLORS[i], label=f"Gauss {order} maximum", lw=2.1)
    ax = axs[0]
    ax.set(
        xticks=bits,
        xlabel="Mantissa precision (bits)",
        ylabel="Absolute difference from Gauss 64, 256 bit",
        title="Convergence over 13 states and 13 pairs",
    )
    ax.legend(frameon=False, fontsize=9)
    ax = axs[1]
    for i, order in enumerate(("24", "40")):
        sub = [
            r
            for r in pairs
            if r["order"] == order
            and r["j"] == "7595"
            and r["source"] in ("step_35", "step_36", "reject_36_01")
        ]
        sub = sorted(sub, key=lambda r: ["step_35", "reject_36_01", "step_36"].index(r["source"]))
        for j, row in enumerate(sub):
            vals = [
                float(row["official_signed"]),
                float(row["term_residual"]),
                float(row["signed"]),
            ]
            pos = np.array([j - 0.22 + i * 0.15, j - 0.22 + i * 0.15, j + 0.20])
            ax.scatter(
                pos[0],
                vals[0],
                s=58,
                marker="o",
                facecolors="none",
                edgecolors=COLORS[i],
                label=f"FP64 G{order}" if not j else None,
            )
            ax.scatter(
                pos[1] + 0.06,
                vals[1],
                s=48,
                marker="+",
                color=COLORS[i],
                label=f"Exact sum G{order}" if not j else None,
            )
            if not i:
                ax.scatter(
                    pos[2],
                    vals[2],
                    s=38,
                    marker="D",
                    color="#213048",
                    label="Full MPFR" if not j else None,
                )
    ax.axhline(0, color="#7a3131", ls="--", lw=1)
    ax.set(
        xticks=[0, 1, 2],
        xticklabels=["35", "36 rejected 01", "36 accepted"],
        title="k = 62.6614 to 62.7336",
        ylabel="Signed residual (positive violates)",
        ylim=(-0.012, 0.0025),
    )
    ax.legend(ncol=3, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.09))
    for ax in axs:
        ax.grid(alpha=0.15)
    save(fig, "precision")


def evolution():
    data = rows(OUT / "states.csv")
    fig, axs = plt.subplots(2, 2, figsize=(10.4, 7), layout="constrained")
    for h, (mc, seed) in enumerate(
        [("100000", "7"), ("100000", "59"), ("500000", "7"), ("500000", "59")]
    ):
        sub = [
            r
            for r in data
            if r["method"] == "Filon" and r["step"] != "399" and r["mc"] == mc and r["seed"] == seed
        ]
        x = [int(r["step"]) for r in sub]
        for ax, key, title in [
            (axs[0, 0], "joint", "Joint positivity objective"),
            (axs[0, 1], "negative_points", "Negative grid points, Y = 0 to 3"),
        ]:
            ax.plot(
                x,
                [float(r[key]) for r in sub],
                "o-",
                color=COLORS[h],
                label=f"{int(mc) // 1000}k / {seed}",
            )
            ax.set(xticks=x, title=title)
    axs[0, 0].legend(frameon=False, ncol=2, fontsize=9)
    sub = [
        r
        for r in rows(OUT / "margins.csv")
        if r["method"] == "Gauss40"
        and r["step"] != "399"
        and r["mc"] == "100000"
        and r["seed"] == "7"
    ]
    for h, (key, label) in enumerate(
        [("slack", "Minimum"), ("slack_5713", "k = 7.1862"), ("slack_7595", "k = 62.6614")]
    ):
        axs[1, 0].semilogy(x, [float(r[key]) for r in sub], "o-", color=COLORS[h], label=label)
    axs[1, 0].set(xticks=x, title="Y = 0 signed slack, Gauss 40")
    axs[1, 0].legend(frameon=False, fontsize=9)
    trials = [r for r in rows(OUT / "proposals.csv") if r["status"] == "accepted"]
    for h, (key, label) in enumerate(
        [("radius", "Trust radius"), ("delta_N_L2", "Actual amplitude norm")]
    ):
        axs[1, 1].semilogy(
            x[1:], [float(r[key]) for r in trials], "o-", color=COLORS[h], label=label
        )
    axs[1, 1].set(xticks=x[1:], title="Physical-amplitude step sizes")
    axs[1, 1].legend(frameon=False, fontsize=9)
    for ax in axs.flat:
        ax.set_xlabel("Accepted mainline state")
        ax.grid(alpha=0.15)
    save(fig, "continuation")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    precision()
    if len(rows(OUT / "states.csv")) > 24:
        evolution()
