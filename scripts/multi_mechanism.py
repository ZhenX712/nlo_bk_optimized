"""Localize the new low-Y rise and reuse the existing finite response decomposition."""

import argparse
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from analyze_radial_restoration import stable_delta_gamma, write_csv
from multi_rapidity import (
    BASE,
    CONFIGS,
    ROOT,
    Experiment,
    H,
    M,
    R,
    atomic_json,
    event,
    pt,
    read,
    saved,
)
from restoration_response import fourier, kernel, trajectory

OUT = M / "mechanism"


def early_trace():
    dest = OUT / "early"
    dest.mkdir(parents=True, exist_ok=True)
    old = {i: ROOT / read(R / f"accepted_updates/step_{i:02d}.json")["source"] for i in [8, 9, 13]}
    history = sorted((M / "accepted_updates").glob("step_*.json"))
    if history:
        f = read(history[-1])
        old[f["index"]] = ROOT / f["source"]
    fields = {}
    records = []
    for mc, seed in CONFIGS:
        for label, d in old.items():
            q = saved(d, mc, seed)
            s = np.load(q / "state.npz")
            gauss = np.load(q / "formal_spectra.npz")
            k = gauss["k"]
            r = s["r"]
            n = s["NrY"][:2]
            scale = np.maximum(0.01 / (1 + (k / 2) ** 2) ** 2, 1e-9)
            den = np.diff(np.log(k)) * np.maximum((scale[:-1] + scale[1:]) * 0.5, 1e-8)
            margin = read(H / "input_provenance.json")["formal_config"]["constraints"][
                "monotonicity_margin"
            ]
            for method in ("Filon", "Gauss24", "Gauss40"):
                b = s["spectrum"][:2] if method == "Filon" else gauss[method][:2]
                slope = np.diff(b, axis=1) / den + margin
                rise = np.where(np.diff(b[1]) > 0)[0]
                assert (slope[0] <= 0).all()
                peak = int(slope[1].argmax())
                records.append(
                    dict(
                        mc=mc,
                        seed=seed,
                        step=label,
                        method=method,
                        rises=len(rise),
                        strict=int((slope[1] > 0).sum()),
                        k_low=float(k[rise.min()]) if len(rise) else None,
                        k_high=float(k[rise.max() + 1]) if len(rise) else None,
                        max_k=float(k[peak]),
                        max_residual=float(slope[1, peak]),
                        initial_at_peak=float(slope[0, peak]),
                        evolution_effect=float(slope[1, peak] - slope[0, peak]),
                    )
                )
                if method == "Gauss40" and (mc, seed) == CONFIGS[0]:
                    fields[label] = (n.copy(), slope.copy())
    write_csv(dest / "history.csv", records)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    zoom = (k[:-1] > 1.8) & (k[:-1] < 2.2)
    original, old_slopes = fields[8]
    attribution = {}
    for key, (n, sl) in fields.items():
        dn = n[0] - original[0]
        dg = stable_delta_gamma(r, original[0], n[0])
        change = sl - old_slopes
        inc = change[1] - change[0]
        np.savez_compressed(
            dest / f"step_{key:02d}.npz",
            r=r,
            k=k,
            N=n,
            delta=dn,
            delta_gamma=dg,
            slopes=sl,
            initial_effect=change[0],
            evolution_effect=inc,
            total_effect=change[1],
        )
        if key != 8:
            axes[0, 0].semilogx(r, dn, label=f"Step {key} − 8")
            axes[0, 1].semilogx(r, dg, label=f"Step {key} − 8")
        for i in range(2):
            axes[1, i].plot(k[:-1][zoom], sl[i, zoom], label=f"Step {key}")
        j = np.argmax(sl[1])
        attribution[key] = dict(
            at_k=float(k[j]),
            before_early=float(old_slopes[1, j]),
            delta_Y0=float(change[0, j]),
            delta_increment=float(inc[j]),
            after_early=float(sl[1, j]),
            delta_N_L2=float(np.linalg.norm(dn)),
            delta_gamma_max=float(abs(dg).max()),
        )
    for ax, ylabel in zip(
        axes.ravel(),
        ["ΔN₀", "Δγ₀", "Strict slope residual at Y=0", "Strict slope residual at Y=0.2"],
    ):
        ax.axhline(0, color=".3", lw=0.7)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
        ax.set_ylabel(ylabel)
    for ax in axes[0]:
        ax.set(xlim=(0.05, 80), xlabel="r [GeV⁻¹]")
    for ax in axes[1]:
        ax.set_xlabel("k [GeV]")
    fig.suptitle("Initial profiles and the first rapidity slice · MC 100000, seed 7 · Gauss40")
    fig.savefig(dest / "history.png", dpi=160)
    plt.close(fig)
    atomic_json(dest / "increment.json", attribution)


def mechanism():
    t = time.perf_counter()
    run = Experiment()
    ref = read(M / "accepted_updates/step_14.json")
    label = "step_14"
    before, after = [pt(saved(p, *CONFIGS[0]) / "state.pt") for p in (BASE, ROOT / ref["source"])]
    # Use the worst initial Y from the actual spectra, not the last slice.
    i = int(before["spectrum"].min(-1).values.argmin())
    trajectory(label, before, after, root=OUT)
    selected = [
        {k: v[: i + 1] for k, v in d.items() if k in ("NrY", "spectrum", "y")}
        for d in (before, after)
    ]
    fourier(run, label, *selected, root=OUT)
    kernel(run, label, BASE, before, after, root=OUT, indices=(0, 1, i))
    event(
        "mechanism",
        step=14,
        selected_y=float(before["y"][i]),
        seconds=time.perf_counter() - t,
        peak_bytes=torch.cuda.max_memory_allocated(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--full", action="store_true")
    args = p.parse_args()
    early_trace()
    if args.full:
        mechanism()
