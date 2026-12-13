"""Check remaining real, initially feasible outputs for an actual restoration target."""

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from adaptive_restoration import audited_gauss
from physical_amplitude import atomic_json, digest, read
from refiner_archive import Q
from refiner_hera import DirectHERA
from restoration_long import audit_grid

from nlo_torch.bk.differentiable import solve_bk_differentiable
from nlo_torch.spectral_refiner import RefinerConfig, SpectralRefiner


def run(r, k, bk, physics, obj):
    records = read(Q / "network/screen_all.json")["records"]
    for number, meta in enumerate([a for a in records if a["initial_pass"]][3:], 4):
        root = Q / f"network/network_{number}"
        root.mkdir(exist_ok=True)
        if (root / "transfer.json").exists() or (root / "failed.json").exists():
            continue
        assert digest(Path(meta["checkpoint"])) == meta["checkpoint_sha256"]
        assert digest(Path(meta["export"])) == meta["export_sha256"]
        source = dict(meta, HERA_fitted=True)
        source["sigma0_GeVm2"] = read(Path(meta["export"]).parent / "evaluation.json")[
            "sigma0_GeVm2"
        ]
        atomic_json(root / "source.json", source)
        with np.load(meta["export"]) as data:
            np.testing.assert_array_equal(data["BK_r"], r.cpu())
            np.testing.assert_array_equal(data["k"], k.cpu())
            n = torch.from_numpy(np.exp(data["BK_log_N"][0])).to(r.device)
        np.savez_compressed(root / "input.npz", r=r.cpu(), k=k.cpu(), N0=n.cpu(), C2=source["C2"])
        config = replace(bk, C2=source["C2"], MCINTPOINTS=100000)
        diagnostic = root / "target_screen"
        diagnostic.mkdir(exist_ok=True)
        try:
            if not (diagnostic / "trajectory.npz").exists():
                start = time.monotonic()
                with torch.no_grad():
                    flow = solve_bk_differentiable(r, n, config, 3.4, 7, method="adaptive")
                torch.save(flow.replay.to("cpu"), diagnostic / "replay.pt")
                np.savez_compressed(
                    diagnostic / "trajectory.npz", r=r.cpu(), y=flow.y.cpu(), N=flow.N.cpu()
                )
                atomic_json(diagnostic / "timing.json", dict(seconds=time.monotonic() - start))
            a = np.load(diagnostic / "trajectory.npz")
            from physical_amplitude import pt

            assert pt(diagnostic / "replay.pt").method == "adaptive"
            spectra = audited_gauss(diagnostic, a["r"], np.log(a["N"]), k.cpu().numpy(), a["y"])
            audits = {
                name: audit_grid(a["y"], k.cpu().numpy(), s, physics)
                for name, s in zip(("Gauss24", "Gauss40"), spectra)
            }
            atomic_json(diagnostic / "audit.json", audits)
            if all(a["all_positive"] and a["all_strict"] for a in audits.values()):
                atomic_json(
                    root / "transfer.json",
                    dict(
                        status="no_positivity_or_strict_target_in_primary_screen",
                        accepted=0,
                        HERA_preserved=False,
                        limitation=(
                            "No smoothness convergence certificate; screening is one MC/seed only"
                        ),
                    ),
                )
                continue
            c = RefinerConfig(
                output=root / "refinement",
                physics=physics,
                bk=config,
                maxy=3.4,
                objective="auto",
                updates=3,
                attempts=3,
                provenance=source,
                hera_allowed_increase=0.0,
            )
            c.hera_evaluator = DirectHERA(r, config, source, root / "direct_HERA")
            from refiner_strict_review import reviewer

            c.strict_reviewer = reviewer(r, n, k, config, 3.4, root / "strict_review")
            result = SpectralRefiner(r, k, c, plan=obj.plan).refine(n)
            accepted = [a for a in result.history if a["status"] == "accepted"]
            atomic_json(
                root / "transfer.json",
                dict(
                    status=result.status,
                    accepted=len(accepted),
                    HERA_preserved=bool(accepted),
                    objective=read(c.output / "result.json")["objective"],
                ),
            )
            if accepted:
                from refiner_long import run as long_run

                long_run(c.output)
        except Exception as exc:
            atomic_json(root / "failed.json", dict(error=repr(exc), HERA_preserved=False))
        print("NETWORK_EXTENSION", number, flush=True)

    from refiner_network_y4 import run as shape_branch

    shape_branch(r, k, bk, physics, obj)


if __name__ == "__main__":
    from physical_amplitude import H, base

    r, _, k, bk, physics, obj, _ = base.setup(H)
    run(r, k, bk, physics, obj)
