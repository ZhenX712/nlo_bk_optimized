"""Independent radial/rapidity convergence and conservative smoothness classification."""

import time
from dataclasses import replace

import numpy as np
import torch
from adaptive_restoration import audited_gauss
from physical_amplitude import H, atomic_json, pt, read
from refiner_archive import SOURCE, Q
from scipy.interpolate import make_interp_spline

from nlo_torch.bk.differentiable import solve_bk_differentiable
from nlo_torch.spectral_refiner.objectives import residuals, slope_anomaly, smoothness_evidence


def forward(label, r, n, bk, k, output_step=0.2, *, maxy=3.4, output_root=None, samples=100000):
    torch.set_default_dtype(torch.float64)
    folder = (Q / "smoothness" if output_root is None else output_root) / label
    folder.mkdir(exist_ok=True, parents=True)
    if not (folder / "trajectory.npz").exists():
        t = time.monotonic()
        with torch.no_grad():
            f = solve_bk_differentiable(
                r,
                n,
                replace(bk, RPOINTS=len(r) - 1, MCINTPOINTS=samples, DE_SOLVER_STEP=output_step),
                maxy,
                7,
                method="adaptive",
            )
        np.savez_compressed(folder / "trajectory.npz", r=r.cpu(), y=f.y.cpu(), N=f.N.cpu())
        torch.save(f.replay.to("cpu"), folder / "replay.pt")
        atomic_json(folder / "timing.json", dict(seconds=time.monotonic() - t))
    a = np.load(folder / "trajectory.npz")
    assert pt(folder / "replay.pt").method == "adaptive", "Cached convergence flow is not adaptive"
    gauss = audited_gauss(folder, a["r"], np.log(a["N"]), k, a["y"])
    targets = np.arange(round(maxy / 0.2) + 1) * 0.2
    take = [int(np.argmin(abs(a["y"] - v))) for v in targets]
    assert np.max(abs(a["y"][take] - targets)) < 1e-12
    return torch.from_numpy(gauss[1][take])


def run(network=None):
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    bk = pt(SOURCE / "mc100000_seed7/replay.pt").config
    if network is None:
        archive = pt(SOURCE / "accepted.pt")
        r, k, n = [archive[x].cuda() for x in ("r", "k", "N0")]
        root, baseline = Q / "smoothness", Q / "strict/start"
    else:
        origin = Q / f"network/network_{network}"
        a = np.load(origin / "input.npz")
        r, k, n = [torch.from_numpy(a[x]).cuda() for x in ("r", "k", "N0")]
        bk = replace(bk, C2=float(a["C2"]))
        root, baseline = origin / "smoothness", origin / "refinement/start"
    root.mkdir(exist_ok=True)
    fine_r = torch.empty(2 * len(r) - 1, device=r.device, dtype=r.dtype)
    fine_r[::2] = r
    fine_r[1::2] = ((r[:-1].log() + r[1:].log()) / 2).exp()
    interpolated = make_interp_spline(np.log(r.cpu()), np.log(n.cpu()), k=5)(np.log(fine_r.cpu()))
    # This is the same production upper clipping of interpolated log amplitude.
    fine_n = torch.from_numpy(np.exp(np.minimum(interpolated, 0))).cuda()
    fine_n[::2] = n
    cached = origin / "shape_y4/grid_validation" if network == 1 else None
    if cached is not None and all(
        (cached / name / "formal_spectra.npz").exists()
        for name in ("radial_1141", "output_step_01")
    ):
        radial = torch.from_numpy(
            np.load(cached / "radial_1141/formal_spectra.npz")["Gauss40"][:18]
        )
        dydata = np.load(cached / "output_step_01/formal_spectra.npz")
        take = [int(abs(dydata["y"] - y).argmin()) for y in np.arange(18) * 0.2]
        rapidity = torch.from_numpy(dydata["Gauss40"][take])
        atomic_json(root / "reuse.json", dict(source=str(cached), same_N0=True, same_C2=bk.C2))
    else:
        radial = forward("radial_1141", fine_r, fine_n, bk, k.cpu().numpy(), output_root=root)
        rapidity = forward("output_step_01", r, n, bk, k.cpu().numpy(), 0.1, output_root=root)
    source = baseline / "mc100000_seed7"
    a = np.load(source / "formal_spectra.npz")
    primary = torch.from_numpy(a["Gauss40"])
    samples = []
    # Full four MC/seed configurations, both independent integrations.
    for mc, seed in ((100000, 7), (100000, 59), (500000, 7), (500000, 59)):
        folder = baseline / f"mc{mc}_seed{seed}"
        if not (folder / "formal_spectra.npz").exists():
            raise FileNotFoundError("Run strict baseline before smoothness validation")
        a = np.load(folder / "formal_spectra.npz")
        samples.extend(torch.from_numpy(a[t]) for t in ("Gauss24", "Gauss40"))
    spectra = torch.stack(samples)
    v, valid = slope_anomaly(spectra, k.cpu())
    ref, _ = slope_anomaly(primary, k.cpu())
    rd, _ = slope_anomaly(radial, k.cpu())
    yd, _ = slope_anomaly(rapidity, k.cpu())
    # Differences are numerical uncertainty envelopes, never physics thresholds.
    span = (v - v.median(0).values).abs().amax(0)
    dr, dy = (rd - ref).abs(), (yd - ref).abs()
    signal = v.abs().amin(0)
    radial_ok = signal > 4 * dr
    rapidity_ok = signal > 4 * dy
    # Original pair signs must be stable in addition to the high-pass signal.
    signs = (spectra > 0).all(0).unfold(-1, 5, 1).all(-1)
    evidence = smoothness_evidence(
        spectra,
        k.cpu(),
        radial_converged=radial_ok,
        rapidity_converged=rapidity_ok,
        integration_resolved=signs,
    )
    # Propagate a conservative argument/accumulation envelope through the exact
    # log-slope stencil. A high-k cancellation cannot become a training target
    # merely because two FP64 quadratures share a bias.
    from adjacent_spectrum import factors
    from numerical_mp import quadrature

    trajectory = np.load(source / "state.npz")
    fp = factors(quadrature, trajectory["r"], trajectory["NrY"], float(k[-1]), 40)
    moment0 = np.abs(fp["measure"]).sum(0)
    moment1 = (np.abs(fp["measure"]) * fp["radii"][:, None]).sum(0)
    bound = (
        64 * np.finfo(float).eps * (moment0[:, None] + moment1[:, None] * k.cpu().numpy()[None, :])
    )
    smin = spectra.amin(0)
    log_error = torch.from_numpy(bound) / torch.where(smin > 0, smin, torch.ones_like(smin))
    x = k.cpu().log()
    propagated = (log_error[:, :-1] + log_error[:, 1:]) / x.diff()
    x = (x[:-1] + x[1:]) / 2
    width = x[3:] - x[:-3]
    for _ in range(3):
        propagated = (propagated[:, :-1] + propagated[:, 1:]) / x.diff()
        x = (x[:-1] + x[1:]) / 2
    propagated *= width**3
    evidence["error"] = torch.maximum(evidence["error"], propagated)
    evidence["support"] &= signal > 4 * evidence["error"]
    np.savez_compressed(
        root / "evidence.npz",
        k=k.cpu(),
        spectrum=spectra,
        primary=primary,
        radial=radial,
        rapidity=rapidity,
        **{a: b for a, b in evidence.items() if torch.is_tensor(b)},
        radial_error=dr,
        rapidity_error=dy,
        spread=span,
    )
    # A candidate oscillation needs alternating local slope excursions. Smooth
    # broad curvature alone remains a diagnostic, not an approved training mask.
    changes = (v[:, :, :-1] * v[:, :, 1:] < 0).unfold(-1, 6, 1).sum(-1).amin(0) >= 3
    actual = torch.zeros_like(evidence["support"])
    actual[:, 3:-3] = evidence["support"][:, 3:-3] & changes
    positive, strict = residuals(spectra, k.cpu())
    complete_slices = (positive <= 0).all(-1).all(0) & (strict <= 0).all(-1).all(0)
    actual &= complete_slices[:, None]
    np.savez_compressed(
        root / "certificate.npz", support=actual, error=evidence["error"], k=k.cpu()
    )
    atomic_json(
        root / "validation.json",
        dict(
            points=int(evidence["support"].sum()),
            alternating_points=int(actual.sum()),
            sources=8,
            radial_nodes=[571, 1141],
            output_step=[0.2, 0.1],
            objective_experimental=True,
            evidence_criteria=(
                "Positive-only, common sign, signal >4 times observed uncertainty "
                "and roundoff, at least three alternating excursions"
            ),
            indices=torch.nonzero(actual).tolist(),
        ),
    )
    print("SMOOTHNESS", int(actual.sum()), flush=True)
    if bool(actual.any()):
        from nlo_torch.spectral_refiner import RefinerConfig, SpectralRefiner

        physics = read(H / "input_provenance.json")["formal_config"]
        cfg = RefinerConfig(
            output=Q / "smooth_refinement" if network is None else origin / "smooth_refinement",
            physics=physics,
            bk=bk,
            maxy=3.4,
            objective="smoothness",
            updates=3,
            attempts=3,
            smooth_certificate=dict(support=actual.cuda(), error=evidence["error"].cuda()),
        )
        if network is not None:
            import shutil

            from refiner_hera import DirectHERA

            cfg.provenance = read(origin / "source.json")
            cfg.hera_allowed_increase = 0.0
            cfg.hera_evaluator = DirectHERA(r, bk, cfg.provenance, origin / "direct_HERA")
            cfg.output.mkdir(exist_ok=True)
            if not (cfg.output / "start").exists():
                shutil.copytree(baseline, cfg.output / "start")
        result = SpectralRefiner(r, k, cfg).refine(n)
        if network is not None and any(a["status"] == "accepted" for a in result.history):
            from refiner_long import run as long_run

            long_run(cfg.output)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--network", nargs="+", type=int)
    args = parser.parse_args()
    if args.network:
        for number in args.network:
            run(number)
        raise SystemExit(0)
    run()
    import subprocess
    import sys

    torch.cuda.empty_cache()
    subprocess.run([sys.executable, "scripts/refiner_finish_auxiliary.py"], check=True)
