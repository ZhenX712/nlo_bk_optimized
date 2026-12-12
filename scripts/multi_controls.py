"""Metric comparison and independent Y=10 comparisons, using persisted trajectory audits."""

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from analyze_radial_restoration import write_csv
from multi_analysis import chain, series
from multi_long import ARCHIVE, LONG
from multi_rapidity import CONFIGS, ROOT, H, M, atomic_json, event, read, saved
from restoration_long import audit_grid


def metric():
    groups = read(M / "metric/design.json")["groups"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
    records = []
    colors = ["#225589", "#bd482a", "#187864"]
    bars = []
    for (name, d), color in zip(groups.items(), colors):
        folder = M / "radial_attribution" / ("metric_" + name)
        z = np.load(folder / "radial.npz")
        p = ROOT / d["selected"]
        summary = read(folder / "summary.json")
        spec = read(p / "proposal.json")
        angle = spec["cosine"]
        v = read(p / "validation.json")
        for mc, seed in CONFIGS:
            key = f"{mc}_{seed}"
            if key not in v["checks"]:
                continue
            c = v["checks"][key]
            a = series(p, mc, seed)
            records.append(
                dict(
                    group=name,
                    mc=mc,
                    seed=seed,
                    passed=c["passed"],
                    gain=c["actual"],
                    negative=a["negative_points"],
                    minimum=a["worst"]["minimum"],
                    low_shape=a["low_shape"],
                    early_rises=a["by_y"][1]["rising_intervals"],
                    kkt_stationarity=spec["kkt"]["stationarity"],
                    projection_cosine=angle,
                    retention=spec["retention"],
                    raw_1_4=summary["raw_predicted_share_1_4"],
                    projected_1_4=summary["r1_4"],
                    q05=summary["q05"],
                    q95=summary["q95"],
                    peak=summary["peak"],
                    gamma_linf=summary["gamma_linf"],
                )
            )
        for ax, key in zip(axes.ravel()[:3], ["delta", "delta_gamma", "contribution"]):
            ax.semilogx(z["r"], z[key], label=name, color=color, lw=1.45)
        bars.append([d["predicted"], d["actual"]])
    write_csv(M / "metric/summary.csv", records)
    for ax, label in zip(axes.ravel()[:3], ["ΔN₀", "Δγ", "G ΔN₀"]):
        ax.set(xlabel="r [GeV⁻¹]", ylabel=label, xlim=(0.02, 60))
        ax.axvspan(1, 4, color="#efb041", alpha=0.18)
        ax.grid(alpha=0.2)
        ax.legend()
    ax = axes[-1, -1]
    for i, title in enumerate(["Predicted", "Actual"]):
        ax.bar(
            np.arange(3) + 0.34 * (i - 0.5),
            np.array(bars)[:, i],
            width=0.34,
            label=title,
            color=["#aac1ce", "#264968"][i],
        )
    ax.set_xticks(range(3), ["A · logits", "B · absolute", "C · relative"])
    ax.set_ylabel("Decrease in joint objective")
    ax.legend()
    fig.suptitle("Metric controls · common amplitude L₂ cap · MC 100k / seed 7")
    fig.savefig(M / "metric/comparison.png", dpi=170)
    plt.close(fig)


def long_track(step, seed):
    return ARCHIVE if step == 13 and seed == 7 else LONG / f"step_{step:02d}_seed{seed}"


def support(k, spectra, cfg):
    settings = cfg["constraints"]
    scale = np.maximum(0.01 / (1 + (k / 2) ** 2) ** 2, 1e-9)
    den = np.diff(np.log(k)) * np.maximum((scale[:-1] + scale[1:]) * 0.5, 1e-8)
    delta = np.diff(spectra, axis=1)
    return {
        "negative": spectra < 0,
        "below_floor": spectra < settings["positive_floor"],
        "rising": delta > 0,
        "strict": delta / den + settings["monotonicity_margin"] > 0,
    }


def long_table(steps):
    last = max(steps)
    rows = []
    bands = []
    transitions = []
    migrations = []
    cfg = read(H / "input_provenance.json")["formal_config"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained", sharex=True)
    for col, seed in enumerate([7, 59]):
        previous = {}
        for idx in (13, last):
            folder = long_track(idx, seed)
            data = read(folder / "audit.json")
            state = np.load(folder / "trajectory.npz")
            ref = np.load(saved(steps[idx], 500000, seed) / "state.npz")
            assert np.array_equal(state["NrY"][:15], ref["NrY"][:15])
            assert np.array_equal(state["y"][:15], ref["y"][:15])
            archive = np.load(folder / "spectrum.npz")
            k = archive["k"]
            assert np.array_equal(k, state["k"]) and np.array_equal(archive["y"], state["y"])
            prov = read(folder / "provenance.json")
            assert (
                prov["MC"] == 500000 and prov["seed"] == seed and prov["C2"] == 0.77971565338098747
            )
            for method in ("Gauss24", "Gauss40"):
                values = data[method]["rows"]
                spectrum = archive[method]
                assert spectrum.dtype == np.float64 and spectrum.shape == (51, 8002)
                assert audit_grid(state["y"], k, spectrum, cfg)["rows"] == values
                flags = support(k, spectrum, cfg)
                if idx == 13:
                    previous[method] = flags
                else:
                    for name, mask in flags.items():
                        introduced = mask & ~previous[method][name]
                        for iy, ik in zip(*np.where(introduced)):
                            migrations.append(
                                dict(
                                    seed=seed,
                                    method=method,
                                    kind=name,
                                    y=values[iy]["y"],
                                    index=int(ik),
                                    k=float(k[ik]),
                                    k_end=float(k[ik + 1])
                                    if name in ("strict", "rising")
                                    else None,
                                )
                            )
                for a in values:
                    rows.append(
                        dict(
                            step=idx,
                            seed=seed,
                            method=method,
                            **{k: v for k, v in a.items() if k != "intervals"},
                        )
                    )
                    for item in a["intervals"]:
                        bands.append(dict(step=idx, seed=seed, method=method, y=a["y"], **item))
                if idx == last:
                    b = read(long_track(13, seed) / "audit.json")[method]["rows"]
                    for x, y in zip(b, values, strict=True):
                        assert x["y"] == y["y"]
                        transitions.append(
                            dict(
                                seed=seed,
                                method=method,
                                y=x["y"],
                                **{
                                    k: y[k] - x[k]
                                    for k in (
                                        "negative",
                                        "below_floor",
                                        "minimum",
                                        "rising",
                                        "strict",
                                        "flat",
                                        "width",
                                    )
                                },
                            )
                        )
            for ax, key in zip(axes[:, col], ["negative", "strict"]):
                ax.plot(
                    [x["y"] for x in values], [x[key] for x in values], ".-", label=f"Step {idx}"
                )
                ax.set_ylabel("Negative points" if key == "negative" else "Strict violations")
                ax.grid(alpha=0.22)
                ax.set_xticks(range(11))
        axes[0, col].set_title(f"Seed {seed}")
        axes[0, col].legend()
        axes[1, col].set_xlabel("Y")
    fig.suptitle("All 51 output slices · MC 500k · independent Gauss40")
    fig.savefig(LONG / "comparison.png", dpi=165)
    plt.close(fig)
    write_csv(LONG / "slices.csv", rows)
    if bands:
        write_csv(LONG / "bands.csv", bands)
    write_csv(LONG / "changes.csv", transitions)
    atomic_json(LONG / "new_violations.json", migrations)


if __name__ == "__main__":
    t = time.perf_counter()
    metric()
    steps = chain()
    if all((long_track(max(steps), s) / "audit.json").exists() for s in (7, 59)):
        long_table(steps)
    event("control_plots", seconds=time.perf_counter() - t)
