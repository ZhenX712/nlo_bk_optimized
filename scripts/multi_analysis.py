"""Post-hoc diagnostics. Reads accepted updates, never proposes or accepts an update."""

import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze_radial_restoration import write_csv
from multi_rapidity import BASE, ROOT, M, atomic_json, base, event, read, saved
from radial_ablation import family_removal
from restoration_attribution import radial, windows
from scipy.interpolate import make_interp_spline

OUT = M / "analysis"
GAMMA = "gamma_nonincreasing"


def chain():
    result = {13: BASE}
    for f in sorted((M / "accepted_updates").glob("step_*.json")):
        row = read(f)
        result[row["index"]] = ROOT / row["source"]
    return result


def series(p, mc=100000, seed=7, method="Filon"):
    return read(saved(p, mc, seed) / "audit.json")[method]


def grouped_conflicts(path, out, positions):
    # Working-set counterfactual only. Never export an update to the search.
    target = out / "grouped_removal.json"
    if target.exists():
        return read(target)
    with np.load(path / "qp.working_qp.npz") as archive:
        q = dict(archive)
    with np.load(path / "candidate.npz") as archive:
        z = dict(archive)
    info = read(path / "qp.json")
    sizes = info["constraint_family_sizes"]
    offsets = np.cumsum([0, *sizes.values()])
    gi = np.searchsorted(offsets[1:], q["indices"], side="right")
    labels = np.asarray(list(sizes))[gi]
    is_gamma = labels == GAMMA
    r = np.zeros(len(gi))
    r[is_gamma] = positions[(q["indices"] - offsets[gi])[is_gamma]]
    early = np.asarray(
        [
            name.startswith(("evolved_early", "evolved_edge_", "evolved_low_", "evolved_flank_"))
            for name in labels
        ]
    )
    g = z["gradient_logits"][z["mask"]]
    if "scale" in z:
        g = g * z["scale"][z["mask"]]
    masks = {
        "gamma_lt_1": is_gamma & (r < 1),
        "gamma_1_4": is_gamma & (r >= 1) & (r <= 4),
        "gamma_gt_4": is_gamma & (r > 4),
        "low_Y": early,
    }
    if "scale" in z or any(s.startswith(("evolved_low_", "evolved_flank_")) for s in sizes):
        masks.update(
            gamma_002_0025=is_gamma & (r >= 0.020) & (r <= 0.025),
            gamma_1_151=is_gamma & (r >= 1) & (r <= 1.51),
        )
    result = {}
    for name, remove in masks.items():
        try:
            d, meta = base.project_qp(
                q["direction"], q["A"][~remove], q["b"][~remove], float(q["radius"])
            )
        except RuntimeError as exc:
            result[name] = dict(error=str(exc))
            continue
        res = q["A"] @ d - q["b"]
        result[name] = dict(
            predicted=float(-g @ d),
            removed=int(remove.sum()),
            omitted_violations=int(np.sum(res[remove] > 0)),
            maximum_excess=float(res[remove].max()) if remove.any() else None,
            norm=meta["trust_norm"],
            predicted_early=float(-(q["A"][labels == "evolved_early"] @ d)[0])
            if np.any(labels == "evolved_early")
            else None,
        )
    atomic_json(target, result)
    return result


def positions(index, path, *, root=M):
    out = root / "gamma" / f"step_{index:02d}"
    out.mkdir(parents=True, exist_ok=True)
    with np.load(path / "candidate.npz") as archive:
        z = dict(archive)
    before, after, r = z["N_before"], z["N_after"], z["r"]
    x = np.log(r)
    probe = np.unique(
        np.r_[np.linspace(np.log(1e-5), np.log(1e3), 12001), np.load(path / "extra_log_r.npy")]
    )
    positions = np.exp(probe)
    arrays = {"r": positions}
    for name, values in (
        ("before", np.log(before)),
        ("after", np.log(after)),
        ("delta", np.log1p((after - before) / before)),
    ):
        curve = make_interp_spline(x, values, k=5)
        for d, field in enumerate(("gamma", "prime"), 1):
            arrays[f"{field}_{name}"] = 0.5 * curve(probe, d)
    for name in ("raw", "projected"):
        linear = np.zeros_like(r)
        linear[z["mask"]] = z[name]
        curve = make_interp_spline(x, linear * z["jacobian"] / before, k=5)
        arrays[f"linear_gamma_{name}"] = 0.5 * curve(probe, 1)
        arrays[f"linear_prime_{name}"] = 0.5 * curve(probe, 2)
    np.savez_compressed(out / "profile.npz", **arrays)
    kkt = read(path / "kkt.json")
    sizes = read(path / "qp.json")["constraint_family_sizes"]
    offset = sum(list(sizes.values())[: list(sizes).index(GAMMA)])
    with np.load(path / "qp.working_qp.npz") as archive:
        q = dict(archive)
    ids = {i - offset: j for j, i in enumerate(q["indices"])}
    rows = []
    for a in kkt["rows"]:
        if a["family"] != GAMMA:
            continue
        i = a["index"]
        j = ids[i]
        assert np.isclose(positions[i], a["r"], atol=0, rtol=5e-15)
        assert np.isclose(np.linalg.norm(q["A"][j]), a["row_norm"])
        rows.append(
            dict(
                step=index,
                **a,
                **{k: v[i] for k, v in arrays.items() if k != "r"},
                raw_linear_excess=q["A"][j] @ z.get("raw_metric", z["raw"]) - q["b"][j],
                projected_linear_excess=q["A"][j] @ z.get("projected_metric", z["projected"])
                - q["b"][j],
            )
        )
    if rows:
        write_csv(out / "active.csv", rows)
    if not (path / "counterfactual.json").exists():
        family_removal(path)
    c = read(path / "counterfactual.json")["removed"]
    full = c["none"]["predicted"]
    assert np.isclose(full, read(path / "proposal.json")["predicted"], rtol=1e-12, atol=1e-18)
    region = []
    for left, right in [(0, 1), (1, 4), (4, 10), (10, 1e5)]:
        group = [a for a in rows if left <= a["r"] < right]
        region.append(
            dict(
                step=index,
                left=left,
                right=right,
                count=len(group),
                dual_sum=sum(a["dual_scaled"] for a in group),
                raw_violated=sum(bool(a["raw_linear_excess"] > 0) for a in group),
                raw_requested=max((a["linear_prime_raw"] for a in group), default=None),
                min_r=min((a["r"] for a in group), default=None),
                max_r=max((a["r"] for a in group), default=None),
            )
        )
    best = max(rows, key=lambda a: a["dual_scaled"], default={"r": None, "dual_scaled": 0.0})
    result = dict(
        step=index,
        active=len(rows),
        in_1_4=region[1]["count"],
        peak=best["r"],
        dual=best["dual_scaled"],
        peak_1_4=max((a["dual_scaled"] for a in rows if 1 <= a["r"] < 4), default=0.0),
        predicted=full,
        no_gamma=c[GAMMA].get("predicted"),
        no_strict=c["Y0_strict_decrease"].get("predicted"),
        omitted=c[GAMMA].get("omitted_violations"),
        unconstrained=c["all"].get("predicted"),
        raw_conflicts=sum(bool(a["raw_linear_excess"] > 0) for a in rows),
    )
    atomic_json(out / "summary.json", dict(**result, regions=region))
    grouped_conflicts(path, out, positions)
    return result, region, rows


def gamma_figure(steps):
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), layout="constrained", sharex="col")
    for col, step in enumerate((min(steps), max(steps))):
        p = M / "gamma" / f"step_{step:02d}"
        d = np.load(p / "profile.npz")
        r = d["r"]
        rows = steps[step]
        axes[0, col].scatter(
            [a["r"] for a in rows], [a["dual_scaled"] for a in rows], s=7, c="#264866"
        )
        axes[0, col].set(title=f"Step {step} · {len(rows)} active γ′ constraints", yscale="log")
        for j, field in enumerate(("gamma", "prime"), 1):
            ax = axes[j, col]
            for k, label in [(f"linear_{field}_raw", "Raw tangent"), (f"{field}_delta", "Actual")]:
                ax.plot(r, d[k], lw=1.1, label=label)
            ax.set_yscale("symlog", linthresh=1e-6 if j == 1 else 1e-5)
        axes[-1, col].set_xlabel("r [GeV⁻¹]")
        for ax in axes[:, col]:
            ax.set(xscale="log", xlim=(1e-5, 1e3))
            ax.axvspan(1, 4, color="#edb751", alpha=0.19)
            ax.grid(alpha=0.2)
    for ax, label in zip(axes[:, 0], ("Scaled dual", "Δγ", "Δγ′")):
        ax.set_ylabel(label)
    axes[1, 0].legend()
    fig.savefig(M / "gamma" / "active.png", dpi=160)
    plt.close(fig)


def gradients(steps):
    gs = {
        f.stem: np.load(f)
        for f in sorted((BASE / "gradients").glob("*.npz"))
        if not f.stem.startswith("edge") and ".tmp" not in f.stem
    }
    assert "positive_sum" in gs
    z = np.load(steps[14] / "candidate.npz")
    mask, r = z["mask"], z["r"]
    records = []
    for name, v in gs.items():
        a, b = v["N0"], v["logits"]
        c = a * (z["N_after"] - z["N_before"])
        entry = dict(
            name=name,
            value=float(v["value"]),
            amp_norm=float(np.linalg.norm(a)),
            logit_norm=float(np.linalg.norm(b)),
            peak_N=r[np.argmax(abs(a))],
            peak_logits=r[np.argmax(abs(b))],
            amp_1_4=windows(r, (a * mask) ** 2)["r1_4"],
            logit_1_4=windows(r, b * b)["r1_4"],
            predicted=-b[mask] @ z["projected"],
            predicted_raw=-b[mask] @ z["raw"],
            predicted_N=-c.sum(),
            contribution_1_4=windows(r, c)["r1_4"],
        )
        records.append(entry)
    write_csv(OUT / "gradient_summary.csv", records)
    labels = list(gs)
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), layout="constrained")
    for ax, key in zip(axes, ["N0", "logits"]):
        u = np.array([v[key] for v in gs.values()])
        scaled = u / np.linalg.norm(u, axis=1, keepdims=True)
        mat = scaled @ scaled.T
        write_csv(
            OUT / f"cosine_{key}.csv",
            [dict(name=label, **dict(zip(labels, row))) for label, row in zip(labels, mat)],
        )
        h = ax.imshow(mat, cmap="RdBu", vmin=-1, vmax=1)
        ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        ax.set_title("Physical amplitudes" if key == "N0" else "Free logits")
        for (i, j), value in np.ndenumerate(mat):
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if abs(value) > 0.65 else "black",
                fontsize=6,
            )
    fig.colorbar(h, ax=axes, shrink=0.67)
    fig.savefig(OUT / "cosines.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout="constrained")
    profiles = {}
    for name, v in gs.items():
        c = v["N0"] * (z["N_after"] - z["N_before"])
        profiles[name] = c
        if not (
            name in ["joint", "early", "guard_positive_09"]
            or name.startswith("positive_")
            and name != "positive_sum"
        ):
            continue
        for ax, val in zip(axes, [-v["N0"], -v["logits"], -c]):
            ax.semilogx(r, val / np.max(abs(val)), label=name, lw=1.35)
    for ax, title in zip(axes, ["−∂L/∂N₀", "−∂L/∂logits", "−G ΔN₀ · step 14"]):
        ax.set_ylabel(title)
        ax.axvspan(1, 4, color="#edb751", alpha=0.17)
        ax.grid(alpha=0.2)
    axes[0].legend(ncols=3, fontsize=8)
    axes[-1].set_xlabel("r [GeV⁻¹] · each curve scaled by peak absolute value")
    fig.savefig(OUT / "gradient_profiles.png", dpi=170)
    plt.close(fig)
    np.savez_compressed(OUT / "per_loss_contributions.npz", r=r, **profiles)


def main():
    t = time.perf_counter()
    tracks = chain()
    z = np.load(BASE / "candidate.npz")
    summary = []
    regions = []
    active = {}
    for i, p in list(tracks.items())[1:]:
        label = f"step_{i:02d}"
        if not (M / "radial_attribution" / label / "summary.json").exists():
            radial(p, label, z["N_after"], out=M / "radial_attribution")
            plt.close("all")
        s, by_r, rows = positions(i, p)
        summary.append(s)
        regions.extend(by_r)
        active[i] = rows
    write_csv(M / "gamma" / "diagnostics.csv", summary)
    write_csv(M / "gamma" / "regions.csv", regions)
    gamma_figure(active)
    if (BASE / "gradients/closure.json").exists():
        gradients(tracks)
    event("radial_gamma_diagnostics", through=max(tracks), seconds=time.perf_counter() - t)


if __name__ == "__main__":
    main()
