"""Plot stored Y2/Y4 spectra only; no BK evolution or numerical integration."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SOURCE = Path(
    "/home/a/xie/nlobk_formal/3phase_gamma_flexible/results/"
    "gamma1_scalar01_seed_22/phase2_restart_y0_logconcave/phase4"
)


def run(output):
    history = json.loads((output / "history.json").read_text())
    final = Path(history[-1]["path"]) / "state.npz"
    before = dict(np.load(SOURCE / "final_gradient_100000/state.npz"))
    after = dict(np.load(final))
    before_high = dict(np.load(SOURCE / "final_500000_seed7/state.npz"))
    after_high = dict(np.load(output / "final_500000_seed7/state.npz"))
    k = before["k"]
    assert all(np.array_equal(k, a["k"]) for a in [after, before_high, after_high])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    for ax, limits in zip(axes, [(2.0, 5.0), (5.0, 11.0)], strict=True):
        window = (k >= limits[0]) & (k <= limits[1])
        for row, y, color in [(0, 2, "#2563eb"), (1, 4, "#dc2626")]:
            for a, name, style in [(before, "start", "--"), (after, "final", "-")]:
                ax.plot(
                    k[window],
                    a["spectrum"][row, window],
                    color=color,
                    ls=style,
                    label=f"Y={y} {name}",
                )
        ax.set(xlim=limits, yscale="log", xlabel="k [GeV]", ylabel="S(k,Y)")
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Experimental Y2/Y4 ordering | stored real BK spectra | 100000 / seed7")
    fig.savefig(output / "spectral_zoom.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), layout="constrained")
    saved = {}
    for low, high, name, color in [
        (before, before_high, "start", "#2563eb"),
        (after, after_high, "final", "#dc2626"),
    ]:
        error = abs(low["spectrum"][:2] - high["spectrum"][:2])
        reliable = np.ones(len(k), dtype=bool)
        for a in [low, high]:
            s = a["spectrum"][:2]
            reliable &= np.isfinite(s).all(0) & (s > 1e-12 + 3 * error).all(0)
        saved[name + "_reliable_k"] = k[reliable]
        for a, budget, style in [(low, "100k", "-"), (high, "500k", ":")]:
            z = np.ma.masked_all(len(k), dtype=np.float64)
            z[reliable] = a["spectrum"][1, reliable] / a["spectrum"][0, reliable]
            saved[name + "_" + budget + "_ratio"] = z[reliable].data
            for ax in axes:
                ax.plot(k, z, color=color, ls=style, label=f"{name} {budget}")
    for ax in axes:
        ax.axhline(1.0, color=".3", lw=0.8)
        ax.axvspan(2.0, 11.0, color=".5", alpha=0.08)
        ax.set(xlabel="k [GeV]", ylabel="S(k,4) / S(k,2)")
        ax.grid(alpha=0.2)
    axes[0].set(
        xscale="log", yscale="log", xlim=(0.1, 100.0), title="Full reliable positive region"
    )
    axes[0].legend(ncol=2, fontsize=9)
    axes[1].set(xlim=(3.0, 11.0), ylim=(0.7, 1.3), title="Intermediate-momentum ratio zoom")
    fig.suptitle("Experimental window [2,11] GeV, zero gap | positive-only ratio")
    fig.savefig(output / "spectral_ratio.png", dpi=170)
    plt.close(fig)
    np.savez_compressed(output / "reliable_ratios.npz", **saved)
    (output / "ratio_plot_policy.json").write_text(
        json.dumps(
            dict(
                ratio_only_positive=True,
                floor=1e-12,
                reliability="Both spectra at both budgets exceed floor + 3*budget discrepancy",
                limitation="Empirical budget filter, not a rigorous quadrature error bound.",
                no_BK_evolution=True,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=SOURCE.parent / "phase4_cross_rapidity")
    run(parser.parse_args().output)
