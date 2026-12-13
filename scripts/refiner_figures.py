"""Standalone scientific figures from actual saved trajectories and update directions."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from refiner_archive import Q
from scipy.interpolate import make_interp_spline


def run():
    dest = Q / "analysis/figures"
    dest.mkdir(parents=True, exist_ok=True)
    for group in [
        Q / "positivity",
        Q / "positivity_recovery",
        Q / "strict",
        Q / "smooth_refinement",
        *[Q / f"network/network_{i}/refinement" for i in (1, 2, 3)],
    ]:
        accepted = []
        for f in sorted(group.glob("update_*/*/acceptance.json")):
            p = f.parent
            meta = json.loads(f.read_text())
            z = np.load(p / "candidate.npz")
            r = z["r"]
            dn = z["N_after"] - z["N_before"]
            g = z["gradient_N0"]
            x = np.log(r)
            gamma = 0.5 * (
                make_interp_spline(x, np.log(z["N_after"]), k=5)(x, 1)
                - make_interp_spline(x, np.log(z["N_before"]), k=5)(x, 1)
            )
            np.savez_compressed(
                p / "radial_response.npz",
                r=r,
                N0=z["N_before"],
                negative_gradient=-g,
                delta=dn,
                delta_gamma=gamma,
                contribution=g * dn,
                relative=dn / z["N_before"],
            )
            fig, axes = plt.subplots(5, 1, figsize=(8, 10), sharex=True, layout="constrained")
            for ax, v, label in zip(
                axes,
                [z["N_before"], -g, dn, gamma, g * dn],
                [
                    "Original N0",
                    "Negative physical gradient",
                    "Actual delta N0",
                    "Delta gamma",
                    "Gradient times delta N0",
                ],
            ):
                ax.plot(r, v, lw=1)
                ax.set_xscale("log")
                ax.set_ylabel(label)
                ax.grid(alpha=0.2)
            axes[-1].set_xlabel("r [GeV^-1]")
            label = group.parent.name + "_" + group.name + "_" + p.parent.name + "_" + p.name
            fig.savefig(dest / (label + ".png"), dpi=150)
            plt.close(fig)
            accepted.append(meta)
        if accepted:
            fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
            steps = np.arange(len(accepted) + 1)
            axes[0].plot(steps, [accepted[0]["loss"][0], *[r["loss"][1] for r in accepted]], "o-")
            axes[1].plot(
                steps, [accepted[0]["counts"][0], *[r["counts"][1] for r in accepted]], "o-"
            )
            axes[0].set_ylabel("Selected objective")
            axes[1].set_ylabel("Negative spectrum points")
            for ax in axes:
                ax.set_xlabel("Accepted update")
                ax.grid(alpha=0.2)
            fig.savefig(dest / (group.parent.name + "_" + group.name + "_progress.png"), dpi=150)
            plt.close(fig)
    smooth = Q / "smoothness/evidence.npz"
    if smooth.exists():
        a = np.load(smooth)
        v = a["highpass"]
        support = a["support"]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        axes[0].plot(np.arange(len(support)) * 0.2, support.sum(-1), "o-")
        axes[0].set(xlabel="Y", ylabel="Points with convergence evidence")
        axes[1].loglog(a["k"][2:-2], np.max(np.abs(v), axis=(0, 1)), label="Observed high pass")
        axes[1].loglog(a["k"][2:-2], np.max(a["error"], axis=0), label="Uncertainty envelope")
        axes[1].set(xlabel="k", ylabel="Local effective-slope variation")
        axes[1].legend()
        fig.savefig(dest / "smoothness_evidence.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    run()
