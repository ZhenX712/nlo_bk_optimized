"""Independent fresh Y=4 shape branch from a real network output, without a Y=3.4 gradient."""

from dataclasses import replace

import numpy as np
import torch
from physical_amplitude import atomic_json, read
from refiner_archive import Q
from refiner_hera import DirectHERA

from nlo_torch.spectral_refiner import RefinerConfig, SpectralRefiner


def run(r, k, bk, physics, obj, *, precision_only=False):
    source = Q / "network/network_1"
    root = source / "shape_y4"
    if (root / "result.json").exists() or (root / "failure.json").exists():
        return
    audits = list((source / "direct_HERA").glob("*/formal_audit.json"))
    if not audits:
        return
    audit = read(audits[0])["Gauss40"]
    selected = [a for a in audit["rows"] if 3.4 < a["y"] <= 4.0]
    if not any(a["strict"] for a in selected) or any(a["below_floor"] for a in selected):
        return
    meta = read(source / "source.json")
    n = torch.from_numpy(np.load(source / "input.npz")["N0"]).to(r.device)
    root.mkdir(exist_ok=True)
    trajectory = np.load(audits[0].parent / "trajectory.npz")
    spectra = np.load(audits[0].parent / "formal_spectra.npz")["Gauss40"]
    from adjacent_spectrum import denominator
    from numerical_local import classify
    from numerical_mp import calculate

    den = denominator(k.cpu().numpy())
    indices, paths = {}, {}
    for y in (3.6, 3.8, 4.0):
        i = round(y / bk.DE_SOLVER_STEP)
        name = f"y{y}"
        indices[name] = np.flatnonzero(np.diff(spectra[i]) / den + 1e-4 > 0).tolist()
        folder = root / f"precision_input/{name}"
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "candidate.npz", r=r.cpu(), N_after=trajectory["N"][i])
        paths[name] = folder
    pairs = sorted({j for js in indices.values() for j in js})
    reference = root / "precision"
    reference.mkdir(exist_ok=True)
    refs = []
    for order, bits in ((24, 128), (40, 128), (40, 256)):
        calculate(paths, reference, order, bits, pairs, 10)
        refs.append(read(reference / f"mp_{order}_{bits}.json")["data"])
    support = torch.zeros((21, len(k) - 1), dtype=torch.bool, device=r.device)
    verdicts = {}
    for name, js in indices.items():
        i = round(float(name[1:]) / bk.DE_SOLVER_STEP)
        verdicts[name] = {}
        for j in js:
            value = classify(
                [a[str(j)]["states"][name]["delta"] for a in refs], refs[-1][str(j)]["den"]
            )
            verdicts[name][j] = value
            support[i, j] = value["status"] == "violation"
    atomic_json(reference / "verdict.json", verdicts)
    np.savez_compressed(reference / "support.npz", support=support.cpu())
    if not bool(support.any()):
        atomic_json(root / "precision_status.json", dict(status="no_reliable_strict_target"))
        return
    atomic_json(
        root / "precision_status.json",
        dict(
            status="certified_local_strict_violations",
            points=int(support.sum()),
            source_MC=500000,
            source_seed=7,
            limitation="Other budgets and seeds still require their actual fresh Y4 baseline audit",
        ),
    )
    if precision_only:
        return
    cfg = RefinerConfig(
        output=root,
        physics=physics,
        bk=replace(bk, C2=meta["C2"]),
        objective="strict",
        maxy=4.0,
        rapidities=(3.6, 3.8, 4.0),
        updates=3,
        attempts=3,
        provenance=dict(meta, HERA_fitted=True),
        hera_allowed_increase=0.0,
        strict_certificate=support,
    )
    cfg.hera_evaluator = DirectHERA(r, cfg.bk, meta, source / "direct_HERA")

    def review(working, eligible):
        from refiner_smoothness import forward
        from scipy.interpolate import make_interp_spline

        from nlo_torch.spectral_refiner.objectives import residuals

        output = root / "grid_validation"
        primary = np.load(working / "mc100000_seed7/formal_spectra.npz")["Gauss40"]
        fine_r = torch.empty(2 * len(r) - 1, device=r.device, dtype=r.dtype)
        fine_r[::2] = r
        fine_r[1::2] = ((r[:-1].log() + r[1:].log()) / 2).exp()
        interpolate = make_interp_spline(np.log(r.cpu()), np.log(n.cpu()), k=5)
        fine_n = torch.from_numpy(np.exp(np.minimum(interpolate(np.log(fine_r.cpu())), 0))).to(
            r.device
        )
        fine_n[::2] = n
        fine = forward(
            "radial_1141", fine_r, fine_n, cfg.bk, k.cpu().numpy(), maxy=4.0, output_root=output
        )
        dy = forward(
            "output_step_01", r, n, cfg.bk, k.cpu().numpy(), 0.1, maxy=4.0, output_root=output
        )
        values = torch.stack((torch.from_numpy(primary), fine, dy))
        slopes = residuals(values, k.cpu())[1]
        error = (slopes[1:] - slopes[0]).abs().amax(0)
        stable = (slopes[0] > 4 * error).to(eligible.device) & eligible
        np.savez_compressed(
            output / "strict_support.npz",
            support=stable.cpu(),
            slopes=slopes,
            error=error,
            k=k.cpu(),
        )
        atomic_json(
            output / "validation.json",
            dict(
                source_MC=100000,
                source_seed=7,
                radial_nodes=[571, 1141],
                output_step=[0.2, 0.1],
                original_points=int(eligible.sum()),
                resolved_points=int(stable.sum()),
                initial_refinement="same formal quintic log-N interpolant, original nodes exact",
                definition=(
                    "Normalized strict residual exceeds 4 times observed radial/rapidity variation"
                ),
            ),
        )
        return stable

    cfg.strict_reviewer = review
    root.mkdir(exist_ok=True)
    atomic_json(
        root / "selection.json",
        dict(
            reason=(
                "No positivity/strict target through3.4; inspect independently observed rising3.6"
            ),
            discovery=str(audits[0]),
            maxy=4.0,
            rapidities=cfg.rapidities,
            reused_historical_gradient=False,
        ),
    )
    result = SpectralRefiner(r, k, cfg, plan=obj.plan).refine(n)
    if any(a["status"] == "accepted" for a in result.history):
        from refiner_long import run as long_run

        long_run(root)


if __name__ == "__main__":
    import argparse

    from physical_amplitude import H, base, pt
    from refiner_archive import SOURCE

    parser = argparse.ArgumentParser()
    parser.add_argument("--precision-only", action="store_true")
    args = parser.parse_args()
    if args.precision_only:
        a = np.load(Q / "network/network_1/input.npz")
        r, k = [torch.from_numpy(a[name]) for name in ("r", "k")]
        bk = pt(SOURCE / "mc100000_seed7/replay.pt").config
        physics = read(H / "input_provenance.json")["formal_config"]
        run(r, k, bk, physics, None, precision_only=True)
    else:
        r, _, k, bk, physics, obj, _ = base.setup(H)
        run(r, k, bk, physics, obj)
