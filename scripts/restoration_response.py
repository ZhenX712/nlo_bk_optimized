"""Finite trajectory response, evolving source split and sparse true VJPs."""

import argparse
import time
from dataclasses import replace

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from adaptive_restoration import ROOT, START, H, R, Run, atomic_json, base, log, pt, read, saved
from analyze_radial_restoration import stable_delta_gamma
from restoration_factors import k1_diagnose, nlo_diagnose

from nlo_torch.bk.differentiable import derivative_components
from nlo_torch.bk.evolution import _evolution_interpolators
from nlo_torch.numerics.momentum_differentiable import fourier_bessel_differentiable


def data(path):
    folder = saved(path, 100000, 7)
    return pt(folder / "state.pt")


def sources(label):
    if label == "step_03":
        return H / "update_01", START
    if label == "ablation":
        return START, ROOT / read(R / "radial_ablation/representative.json")["path"]
    ref = read(R / "accepted_updates" / f"{label}.json")
    return ROOT / ref["parent"], ROOT / ref["source"]


def trajectory(label, before, after, *, root=R):
    r, y, n1, n2 = [x.numpy() for x in (before["r"], before["y"], before["NrY"], after["NrY"])]
    assert torch.equal(before["r"], after["r"]) and torch.equal(before["y"], after["y"])
    dn = n2 - n1
    reln = dn / n1
    out = root / "bk_response" / label
    out.mkdir(exist_ok=True, parents=True)
    bound = (r >= 1.199) & (r <= 3.702)
    delta_gamma = stable_delta_gamma(r, n1[0], n2[0])
    np.savez_compressed(
        out / "finite.npz", r=r, y=y, dN=dn, relative=reln, delta_gamma0=delta_gamma
    )
    rows = []
    for yy, d, ratio in zip(y, dn, reln):
        idx = np.argmax(abs(d))
        rows.append(
            dict(
                y=float(yy),
                peak_r=float(r[idx]),
                peak=float(d[idx]),
                relative_peak=float(abs(ratio).max()),
                outside_L2=float(np.linalg.norm(d[~bound])),
                outside_energy_share=float((d[~bound] @ d[~bound]) / (d @ d)),
                outside_Linf=float(abs(d[~bound]).max()),
                large_r_Linf=float(abs(d[r >= 10]).max()),
                gamma0_correlation=float(np.corrcoef(delta_gamma, d)[0, 1]),
            )
        )
    atomic_json(out / "response.json", rows)
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), layout="constrained")
    for i, (a, title) in enumerate([(dn, "ΔN"), (reln, "ΔN / N before")]):
        m = abs(a).max()
        top, mid = axes[0, i], axes[1, i]
        im = top.pcolormesh(r, y, a, cmap="RdBu_r", vmin=-m, vmax=m, shading="auto")
        fig.colorbar(im, ax=top)
        top.set(title=title, ylabel="Y")
        for j in ((0,1,2,4,5,6,8,10) if len(y)==11 else (0,1,2,5,9,10,12,len(y)-1)):
            mid.plot(r, a[j], label=f"{y[j]:.1f}", color=plt.cm.viridis(j / len(y)))
        mid.legend(ncol=4, fontsize=8)
        for ax in (top, mid):
            ax.set(xscale="log", xlabel="r [GeV⁻¹]")
            for v in [1.199, 3.702]:
                ax.axvline(v, color="0.4", ls=":", lw=0.8)
    axes[2, 0].plot(y, [x["peak_r"] for x in rows], "o-")
    axes[2, 0].set(xlabel="Y", ylabel="Peak |ΔN| radius [GeV⁻¹]")
    axes[2, 1].plot(y, [x["outside_energy_share"] for x in rows], "o-")
    axes[2, 1].set(xlabel="Y", ylabel="Fraction of Σ ΔN² outside [1.199, 3.702]")
    fig.suptitle(f"{label}   ·   fresh adaptive trajectories")
    fig.savefig(out / "propagation.png", dpi=155)
    for ax in axes[:2].ravel():
        ax.set_xlim(0.55, 25.0)
    fig.savefig(out / "propagation_zoom.png", dpi=150)
    plt.close(fig)
    return rows


def band_partition(r):
    bounds = np.array([1.0, 1.199, 3.702, 10.0])
    return np.stack(
        [
            a
            for a in [
                r < 1,
                (r >= 1) & (r < bounds[1]),
                (r >= bounds[1]) & (r <= bounds[2]),
                (r > bounds[2]) & (r < 10),
                r >= 10,
            ]
        ]
    )


@torch.no_grad()
def fourier(run, label, before, after, *, root=R):
    out = root / "fourier_response" / label
    out.mkdir(exist_ok=True, parents=True)
    if (out / "summary.json").exists():
        return
    a, b = before["NrY"].cuda(), after["NrY"].cuda()
    sa, sb = before["spectrum"].cuda(), after["spectrum"].cuda()
    ik = int(sa[-1].argmin())
    worst = base.worst_interval(sa[-1:], before["y"][-1:], run.k, 1e-12)
    lo, hi = worst["left"], worst["right"] + 1
    k = run.k[lo:hi]
    plan = replace(run.obj.plan, k=k, moments=run.obj.plan.moments[lo:hi])

    def spectrum(n):
        return fourier_bessel_differentiable(run.r[:-1], n[:, :-1], k, plan=plan)

    masks = band_partition(run.rn)
    assert np.all(masks.sum(0) == 1)
    actual = (sb - sa)[:, lo:hi]
    orders = []
    isolated = []
    s0 = spectrum(a)
    for order in [range(5), reversed(range(5))]:
        current = a
        previous = s0
        parts = torch.zeros((5, *actual.shape), device=a.device, dtype=a.dtype)
        for index in order:
            mask = torch.from_numpy(masks[index]).cuda()
            current = torch.where(mask, b, current)
            new = spectrum(current)
            parts[index] = new - previous
            previous = new
            if len(orders) == 0:
                isolated.append(spectrum(torch.where(mask, b, a)) - s0)
        orders.append(parts)
    averaged = (orders[0] + orders[1]) / 2
    residual = actual - averaged.sum(0)
    interaction = actual - torch.stack(isolated).sum(0)
    assert bool(torch.isfinite(averaged).all()) and float(residual.abs().max()) < 2e-10
    j = ik - lo
    np.savez_compressed(
        out / "decomposition.npz",
        y=before["y"].numpy(),
        k=k.cpu().numpy(),
        delta=actual.cpu().numpy(),
        masks=masks,
        path_forward=orders[0].cpu().numpy(),
        path_reverse=orders[1].cpu().numpy(),
        isolated=torch.stack(isolated).cpu().numpy(),
        interaction=interaction.cpu().numpy(),
        average=averaged.cpu().numpy(),
        residual=residual.cpu().numpy(),
    )
    atomic_json(
        out / "summary.json",
        dict(
            k_star=float(k[j]),
            index=ik,
            interval=worst,
            groups=["<1", "[1,1.199)", "[1.199,3.702]", "(3.702,10)", ">=10"],
            delta_at_star=float(actual[-1, j]),
            contributions=averaged[:, -1, j].tolist(),
            interval_means=averaged[:, -1].mean(-1).tolist(),
            residual_max=float(residual.abs().max()),
            interaction_max=float(interaction.abs().max()),
            interaction_at_star=float(interaction[-1, j]),
            order_difference_max=float((orders[0] - orders[1]).abs().max()),
        ),
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax in axes:
        ax.axhline(0, color="0.5", lw=0.6)
    axes[0].plot(k.cpu(), sa[-1, lo:hi].cpu(), label="Before")
    axes[0].plot(k.cpu(), sb[-1, lo:hi].cpu(), label="After")
    axes[0].set(xlabel="k [GeV]", ylabel=f"S(k, Y={float(before['y'][-1]):.3g})")
    for series, name in zip(averaged[:, -1], read(out / "summary.json")["groups"]):
        axes[1].plot(k.cpu(), series.cpu(), label=name)
    axes[1].plot(k.cpu(), actual[-1].cpu(), "k--", label="Total")
    axes[1].set(xlabel="k [GeV]", ylabel="ΔS from evolved radial intervals")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.savefig(out / "fourier.png", dpi=145)
    plt.close(fig)


@torch.no_grad()
def kernel(run, label, parent, before, after, *, root=R, indices=(0,5,10)):
    folder = root / "kernel_decomposition" / label
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "summary.json").exists():
        return
    p = pt(saved(parent, 100000, 7) / "replay.pt").to("cuda")
    assert p.seed == 7 and p.config == replace(run.bk, MCINTPOINTS=100000)
    r = run.r
    states = torch.stack((before["NrY"], after["NrY"])).cuda()
    y = before["y"].numpy()
    rhs_file = folder / "rhs.npz"
    if not rhs_file.exists():
        result = []
        epochs = []
        for i, yy in enumerate(y):
            epoch = min(int(np.floor(yy + 1e-10)), max(p.epochs))
            epochs.append(epoch)
            result.append(
                torch.stack(
                    [
                        torch.stack(
                            derivative_components(
                                r,
                                n,
                                p.config,
                                p.epochs[epoch].prepared,
                                radial_order=p.radial_order,
                                angular_order=p.angular_order,
                            )
                        )
                        for n in states[:, i]
                    ]
                )
            )
        rhs = torch.stack(result).cpu().numpy()
        np.savez_compressed(
            rhs_file, r=run.rn, y=y, F=rhs, delta=rhs[:, 1] - rhs[:, 0], epochs=epochs
        )
    v = np.load(rhs_file)
    delta = v["delta"]
    error = np.max(abs(delta[:, :3].sum(1) - delta[:, 3]))
    assert error < 1e-12
    positions = [
        int(np.argmin(abs(np.log(run.rn / a))))
        for a in [0.003839, 0.1, 1.0, 3.0, 5.0, 10.0, 20.0, 30.0]
    ]
    details = []
    for i in indices:
        interps = [_evolution_interpolators(n, r, p.config) for n in states[:, i]]
        for j in positions:
            file = folder / f"y{i:02d}_r{j:03d}.npz"
            if not file.exists():
                one = k1_diagnose(r[j], r, [s[0] for s in interps], p.config, [1.199, 3.702])
                nlo = nlo_diagnose(
                    r[j],
                    p.epochs[int(v["epochs"][i])].prepared,
                    [s[1] for s in interps],
                    p.config,
                    [1.199, 3.702],
                )
                np.savez_compressed(file, **one, **nlo)
            row = np.load(file)
            f1 = row["k1_parts"].sum(0)
            f2 = row["nlo_subparts"][:4]
            ff = row["nlo_subparts"][4:]
            guard = float(row["nlo_groups"][2])
            d = delta[i, :3, j]
            err = np.array([f1.sum(), f2.sum() + guard, ff.sum()]) - d
            details.append(
                dict(
                    y=float(y[i]),
                    r=float(run.rn[j]),
                    native=d.tolist(),
                    K1_parent_X_Y=f1.tolist(),
                    K2_outer_end_bridge_other=f2.tolist(),
                    guard=guard,
                    switch_fraction=float(row["guard_switch_fraction"]),
                    Kf_outer_left_right=ff.tolist(),
                    K2_Kf_X_Y_Xp_Yp_Z=row["roles"].tolist(),
                    K1_inside=row["k1_changed_radius_support"].sum(0)[:, 1].tolist(),
                    K2_Kf_inside=row["nlo_changed_radius_support"][:, 1].tolist(),
                    residual=err.tolist(),
                )
            )
    zones = {}
    for name, mask in [
        ("main", (run.rn >= 1.199) & (run.rn <= 3.702)),
        ("larger", (run.rn > 3.702) & (run.rn < 10)),
        ("tail", run.rn >= 10),
    ]:
        arr = delta[:, :, mask]
        zones[name] = [
            dict(
                y=float(yy),
                L1=np.abs(x).sum(-1).tolist(),
                signed_projection=(x[:3] @ x[3] / (x[3] @ x[3])).tolist()
                if x[3] @ x[3] > 0
                else None,
            )
            for yy, x in zip(y, arr)
        ]
    maxerr = np.max(np.abs([d["residual"] for d in details]), axis=0)
    atomic_json(
        folder / "summary.json",
        dict(
            rhs_residual=float(error),
            per_factor_max_error=maxerr.tolist(),
            scope=(
                "Frozen before geometry. Right epoch at interior boundaries and left at final Y. "
                "Independent finite response, not integrated causal fractions."
            ),
            epoch_hashes=p.metadata()["epochs"],
            zones=zones,
            details=details,
        ),
    )
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, i in zip(axes, indices):
        for component, name in zip(delta[i], ["K1", "K2", "Kf", "total"]):
            ax.semilogx(run.rn, component, label=name)
        ax.set(xlim=(0.05, 100), title=f"Y = {y[i]:.1f}", xlabel="Parent r [GeV⁻¹]", ylabel="Δ RHS")
    axes[-1].legend()
    fig.savefig(folder / "components.png", dpi=145)
    plt.close(fig)


def chain(run):
    """At step 3 only Y=1.8,2 have a nonzero positivity loss. Reuse the full VJP."""
    path = R / "bk_response/chain"
    path.mkdir(exist_ok=True)
    if (path / "summary.json").exists():
        return
    state = data(START)
    plan = pt(saved(START, 100000, 7) / "replay.pt").to("cuda")
    n = run.n.clone().requires_grad_()
    f, s, timing = base.forward(run.r, n, run.bk, 100000, 7, run.obj, replay=plan, gradient=True)
    assert torch.equal(f.N.detach().cpu(), state["NrY"]) and torch.equal(
        s.detach().cpu(), state["spectrum"]
    )
    loss = base.restoration_loss(s, run.obj)
    ds, dy = torch.autograd.grad(loss, (s, f.N), retain_graph=True)
    assert torch.equal(torch.where(ds.abs().sum(-1) > 0)[0], torch.tensor([9, 10], device="cuda"))
    kstar = int(s[-1].detach().argmin())
    reg = base.worst_interval(s.detach(), f.y, run.k, 1e-12)
    assert reg["iy"] == 10 and not bool(
        ds[-1, : reg["left"]].any() | ds[-1, reg["right"] + 1 :].any()
    )
    targets = {"star": s[-1, kstar], "loss_y2": base.restoration_loss(s[-1:], run.obj)}
    np.savez_compressed(
        path / "intermediate.npz",
        r=run.rn,
        y=f.y.cpu().numpy(),
        k=run.kn,
        dL_dS=ds.cpu().numpy(),
        dL_dN_direct=dy.cpu().numpy(),
    )
    grads = {}
    for name, scalar in targets.items():
        file = path / (name + ".npz")
        if not file.exists():
            start = time.perf_counter()
            g, gy = torch.autograd.grad(scalar, (n, f.N), retain_graph=True)
            torch.cuda.synchronize()
            assert bool(torch.isfinite(g).all() & torch.isfinite(gy).all())
            np.savez_compressed(
                file, N0=g.cpu().numpy(), NrY=gy.cpu().numpy(), seconds=time.perf_counter() - start
            )
        grads[name] = np.load(file)["N0"]
    grads["loss_y18"] = run.gn.cpu().numpy() - grads["loss_y2"]
    grads["all"] = run.gn.cpu().numpy()
    labels = list(grads)
    arr = np.stack(list(grads.values()))
    gz = arr * run.jac.cpu().numpy()

    def cos(x):
        z = x / np.linalg.norm(x, axis=1)[:, None]
        return (z @ z.T).tolist()

    np.savez_compressed(path / "gradients.npz", r=run.rn, labels=labels, N0=arr, logits=gz)
    atomic_json(
        path / "summary.json",
        dict(
            **timing,
            k_star=float(run.k[kstar]),
            region=reg,
            labels=labels,
            peaks=run.rn[np.argmax(abs(arr), axis=1)].tolist(),
            logit_peaks=run.rn[np.argmax(abs(gz), axis=1)].tolist(),
            amplitude_cosine=cos(arr),
            logit_cosine=cos(gz),
            frozen_replay=True,
            loss_y18="total minus Y2 VJP; verified zero dL/dS on all other outputs",
        ),
    )
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), layout="constrained")
    for ax, mat, title in zip(axes, [arr, gz], ["Initial amplitude", "Logits"]):
        for row, key in zip(mat, labels):
            ax.semilogx(run.rn, row / abs(row).max(), label=key)
        ax.set(xlabel="r [GeV⁻¹]", ylabel=title + " sensitivity / max abs")
    axes[0].legend(ncol=4, fontsize=8)
    fig.savefig(path / "chain.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("labels", nargs="+")
    args = parser.parse_args()
    runner = None
    for label in args.labels:
        start = time.perf_counter()
        if runner is None:
            runner = Run()
        torch.cuda.reset_peak_memory_stats()
        if label == "chain":
            chain(runner)
        else:
            parent, path = sources(label)
            a, b = data(parent), data(path)
            trajectory(label, a, b)
            fourier(runner, label, a, b)
            kernel(runner, label, parent, a, b)
        log(
            "response",
            label=label,
            seconds=time.perf_counter() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
        )
