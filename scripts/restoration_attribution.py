"""Per-step discrete G·ΔN decomposition and radial diagnostics."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from adaptive_restoration import ROOT, START, H, R, atomic_json, read
from analyze_radial_restoration import partition_statistics, stable_delta_gamma, write_csv
from radial_ablation import family_removal

OUT = R / "radial_attribution"


def by_n(n):
    return {"dilute": n < 0.1, "transition": (n >= 0.1) & (n < 0.9), "saturated": n >= 0.9}


def windows(r, c):
    mass = abs(c)
    cdf = mass.cumsum() / mass.sum()
    i, j = np.searchsorted(cdf, [0.05, 0.95])
    return dict(
        q05=float(r[i]),
        q95=float(r[j]),
        peak=float(r[mass.argmax()]),
        covered=float(mass[i : j + 1].sum() / mass.sum()),
        r1_4=float(mass[(r >= 1) & (r <= 4)].sum() / mass.sum()),
    )


def radial(path, label, original, *, out=OUT):
    z = np.load(path / "candidate.npz")
    before, after, g, gz, jac, r, active = [
        z[k]
        for k in ("N_before", "N_after", "gradient_N0", "gradient_logits", "jacobian", "r", "mask")
    ]
    delta = after - before
    c = g * delta
    p = read(path / "proposal.json")
    np.testing.assert_allclose(-c.sum(), p["predicted_N"], atol=2e-17, rtol=1e-12)
    np.testing.assert_allclose(g * jac, gz, rtol=5e-15, atol=1e-30)
    assert np.array_equal(before[~active], after[~active])
    win = windows(r, c)
    regs = []
    for kind, masks in [
        ("original", by_n(original)),
        ("current", by_n(before)),
        (
            "fixed",
            {
                "r<1": r < 1,
                "1<=r<4": (r >= 1) & (r < 4),
                "4<=r<10": (r >= 4) & (r < 10),
                "r>=10": r >= 10,
            },
        ),
    ]:
        regs.extend([dict(partition=kind, **row) for row in partition_statistics(c, masks)])
    dg = stable_delta_gamma(r, before, after)
    cdf = abs(c).cumsum() / abs(c).sum()
    units = np.zeros_like(r)
    raw, projected = units.copy(), units.copy()
    raw[active] = z["raw"]
    projected[active] = z["projected"]
    summary = dict(
        **win,
        g_peak=float(r[abs(g).argmax()]),
        logit_peak=float(r[abs(gz).argmax()]),
        gamma_peak=float(r[abs(dg).argmax()]),
        delta_peak=float(r[abs(delta).argmax()]),
        gamma_linf=float(abs(dg).max()),
        raw_mass_1_4=windows(r, g)["r1_4"],
        amplitude_prediction_1_4=windows(r, np.square(g * active))["r1_4"],
        fixed_G_squared_fraction=float(np.sum(g[~active] ** 2) / np.sum(g**2)),
        jac_at_G_peak=float(jac[abs(g).argmax()]),
        jac_at_Gz_peak=float(jac[abs(gz).argmax()]),
        logit_mass_1_4=windows(r, gz)["r1_4"],
        raw_predicted_share_1_4=windows(r, gz * raw)["r1_4"],
        regions=regs,
    )
    folder = out / label
    folder.mkdir(exist_ok=True)
    np.savez_compressed(
        folder / "radial.npz",
        r=r,
        N_before=before,
        N_after=after,
        G=g,
        Gz=gz,
        jacobian=jac,
        delta=delta,
        relative=delta / before,
        contribution=c,
        delta_gamma=dg,
        raw=raw,
        projected=projected,
        cumulative_net=c.cumsum(),
        absolute_cdf=cdf,
    )
    atomic_json(folder / "summary.json", summary)
    write_csv(folder / "regions.csv", regs)
    fig, axes = plt.subplots(6, 2, figsize=(13, 14), layout="constrained")
    fields = [
        ("Initial N", before),
        ("∂L/∂N", g),
        ("∂L/∂u", gz),
        ("dN/du", jac),
        ("Logit direction", raw),
        ("Actual ΔN", delta),
        ("ΔN/N", delta / before),
        ("Δγ", dg),
        ("G ΔN", c),
        ("Cumulative |G ΔN| fraction", cdf),
    ]
    for ax, (name, field) in zip(axes.ravel(), fields):
        ax.set(xscale="log", xlim=(r.min(), r.max()), ylabel=name)
        ax.axvspan(win["q05"], win["q95"], color="#f4b849", alpha=0.21)
        ax.plot(r, field, color="#1a5481", lw=1.2, label="Before" if name == "Initial N" else "Raw")
        ax.grid(alpha=0.18)
    axes[0, 0].plot(r, after, "--", color="#be4b29", label="After")
    axes[0, 0].set_yscale("log")
    axes[0, 0].legend()
    axes[2, 0].plot(r, projected, "--", color="#be4b29", label="Projected")
    axes[2, 0].legend()
    rows = read(path / "kkt.json")["rows"]
    for key, ax in zip(("r", "k"), axes[-1]):
        for family in sorted({x["family"] for x in rows if key in x}):
            items = [x for x in rows if x["family"] == family and key in x]
            ax.scatter(
                [x[key] for x in items], [x["dual_scaled"] for x in items], s=9, label=family
            )
        ax.set(
            xscale="log",
            xlabel="r [GeV⁻¹]" if key == "r" else "k [GeV]",
            ylabel="Normalized QP multiplier",
        )
        if ax.collections:
            ax.legend(fontsize=8)
    fig.suptitle(f"{label}   ·   5–95% |G ΔN| at r = {win['q05']:.3g}–{win['q95']:.3g} GeV⁻¹")
    fig.savefig(folder / "fields.png", dpi=145)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for ax, kind in zip(axes, [("original", "current"), ("fixed",)]):
        values = [row for row in regs if row["partition"] in kind]
        pos = np.arange(len(values))
        for fld, cname, col in [
            ("favorable_decrease", "Favorable", "#197467"),
            ("adverse_increase", "Offset", "#cc5832"),
        ]:
            signed = np.array([v[fld] for v in values]) * (1 if fld == "favorable_decrease" else -1)
            ax.barh(pos, signed, color=col, label=cname)
        ax.set_yticks(pos, [v["partition"] + " / " + v["region"] for v in values])
        ax.set_xscale("symlog", linthresh=1e-12)
        ax.set_xlabel("Predicted decrease (+) or offset (−)")
        ax.axvline(0, lw=0.6, color="0.4")
        ax.legend(loc="best", fontsize=8)
    fig.suptitle(label + "   ·   signed contributions by region")
    fig.savefig(folder / "regions.png", dpi=135)
    plt.close(fig)
    return summary


def analyze():
    history = sorted((R / "accepted_updates").glob("step_*.json"))
    if not history:
        return
    baseline = np.load(H / "analysis_mc100000/portable_gradients_and_state.npz")
    origin = baseline["N0"]
    step3 = np.load(START / "accepted_portable.npz")["N0"]
    g3 = np.load(START / "after_gradients_portable.npz")["gradient_N0"]
    after = step3
    local = 0.0
    actual = 0.0
    rows = []
    expected = g3
    for file in history:
        step = read(file)
        path = ROOT / step["source"]
        cand = np.load(path / "candidate.npz")
        assert np.array_equal(after, cand["N_before"])
        assert np.array_equal(expected, cand["gradient_N0"])
        after = cand["N_after"]
        summary = radial(path, file.stem, origin)
        if not (path / "counterfactual.json").exists():
            family_removal(path)
        actual += step["actual"]
        local += step["predicted_N"]
        expected = np.load(path / "after_gradients.npz")["gradient_N0"]
        rows.append(
            dict(
                step=step["index"],
                actual=step["actual"],
                predicted_N=step["predicted_N"],
                local_sum=local,
                actual_sum=actual,
                G3_prediction=float(-g3 @ (after - step3)),
                G_archive_prediction=float(-baseline["positive_all_y_N0"] @ (after - origin)),
                **{k: v for k, v in summary.items() if k != "regions"},
            )
        )
    write_csv(OUT / "migration.csv", rows)
    original = read(H / "radial_attribution/summary.json")
    atomic_json(
        OUT / "accumulated.json",
        dict(
            **rows[-1],
            all_steps_local_sum=local - original["stepwise_prediction_sum"],
            all_steps_actual=actual - original["actual_total_loss_change"],
        ),
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    x = [v["step"] for v in rows]
    for key in ["q05", "peak", "q95"]:
        axes[0].plot(x, [v[key] for v in rows], "o-", label=key)
    for key in ["actual_sum", "G3_prediction", "local_sum"]:
        axes[1].plot(x, [v[key] for v in rows], "o-", label=key)
    for ax in axes:
        ax.set(xlabel="Accepted step", xticks=x)
        ax.legend()
    axes[0].set_ylabel("Radius [GeV⁻¹]")
    axes[1].set_ylabel("Cumulative decrease from step 3")
    fig.savefig(OUT / "migration.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for key, label in [
        ("amplitude_prediction_1_4", "Amplitude"),
        ("raw_predicted_share_1_4", "Logits"),
        ("r1_4", "Accepted"),
    ]:
        axes[0].plot(x, [100 * v[key] for v in rows], "o-", label=label)
    axes[0].set(ylabel="Share in r = 1–4 GeV⁻¹ [%]", ylim=(-2, 102))
    for key, label in [
        ("jac_at_G_peak", "Amplitude sensitivity peak"),
        ("jac_at_Gz_peak", "Logit sensitivity peak"),
    ]:
        axes[1].semilogy(x, [v[key] for v in rows], "o-", label=label)
    axes[1].set(ylabel="Parameterization Jacobian dN/du")
    for ax in axes:
        ax.set(xlabel="Accepted step", xticks=x)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(OUT / "metric.png", dpi=150)
    plt.close(fig)
    return rows


if __name__ == "__main__":
    analyze()
