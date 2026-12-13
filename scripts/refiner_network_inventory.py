"""Select real archived network outputs by their original provenance and current Y0 audits."""

from pathlib import Path

import numpy as np
import torch
from physical_amplitude import H, atomic_json, base, digest, read
from refiner_archive import Q


def run():
    torch.set_num_threads(4)
    source = Path("/home/a/xie/nlobk_formal")
    records = []
    for p in sorted(source.glob("3phase_*/results/**/predictions.npz")):
        e = p.parent / "evaluation.json"
        checkpoint = p.parent / "last.pt"
        if not e.exists() or not checkpoint.exists():
            continue
        meta = read(e)
        if not meta.get("model_architecture") or "checkpoint_sha256" not in meta:
            continue
        if digest(checkpoint) != meta["checkpoint_sha256"]:
            continue
        with np.load(p) as a:
            if not {"BK_r", "BK_log_N", "C2"} <= set(a.files):
                continue
            r = a["BK_r"]
            n = np.exp(a["BK_log_N"][0])
            if len(r) != 571:
                continue
            if n.shape != r.shape:
                continue
            k = a["k"]
            c2 = float(a["C2"])
        records.append(
            dict(
                export=str(p),
                checkpoint=str(checkpoint),
                checkpoint_sha256=meta["checkpoint_sha256"],
                export_sha256=digest(p),
                C2=c2,
                architecture=meta["model_architecture"],
                original_structure=meta.get("structure", {}).get("passed"),
                original_spectral=meta.get("export_grid_monotonicity", {}).get("passed"),
                original_HERA_chi2=407 * meta.get("correlated_chi2_per_point", float("inf")),
                n=n,
                r=r,
                k=k,
            )
        )
    (Q / "network").mkdir(exist_ok=True)
    # Prefer distinct actual networks whose original audits passed.
    records.sort(
        key=lambda d: (
            not bool(d["original_structure"] and d["original_spectral"]),
            not bool(d["original_structure"]),
            d["original_HERA_chi2"],
        )
    )
    seen = set()
    selected = []
    for item in records:
        sha = item["checkpoint_sha256"]
        if sha in seen:
            continue
        seen.add(sha)
        if len(selected) < 3:
            selected.append(item)
    objbase = base.setup(H)
    for i, rec in enumerate(selected):
        dest = Q / "network" / f"network_{i + 1}"
        dest.mkdir(exist_ok=True)
        np.savez_compressed(
            dest / "input.npz", r=rec.pop("r"), k=rec.pop("k"), N0=rec.pop("n"), C2=rec["C2"]
        )
        a = np.load(dest / "input.npz")
        # Do not silently change the exported grid or physical thresholds.
        if np.array_equal(a["r"], objbase[0].cpu()) and np.array_equal(a["k"], objbase[2].cpu()):
            n = torch.from_numpy(a["N0"]).cuda()
            constraints = base.InitialConstraints(objbase[0], n, objbase[5])
            rec["current_initial"] = constraints.audit(n)
            from verify_constrained_candidates import gamma_extrema_audit

            rec["continuous_gamma"] = gamma_extrema_audit(objbase[0], n)
            np.savez_compressed(
                dest / "residuals.npz",
                **{k: v.detach().cpu() for k, v in constraints.families(n).items()},
            )
        else:
            rec["grid_requires_own_plan"] = True
        atomic_json(dest / "source.json", rec)
        print(i + 1, rec, flush=True)
    atomic_json(
        Q / "network/inventory.json",
        dict(
            candidates=len(records),
            selected=selected,
            all=[{k: v for k, v in d.items() if k not in ("r", "k", "n")} for d in records],
            producer_frozen=True,
            hera_total_allowance=0.0,
        ),
    )


if __name__ == "__main__":
    run()
