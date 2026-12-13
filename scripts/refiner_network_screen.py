"""Audit every distinct real checkpoint before preferring transferable sources."""

import shutil
from pathlib import Path

import numpy as np
import torch
from physical_amplitude import H, atomic_json, base, read
from refiner_archive import Q
from verify_constrained_candidates import gamma_extrema_audit


def run():
    inventory = read(Q / "network/inventory.json")
    r, _, k, bk, physics, obj, _ = base.setup(H)
    records = []
    seen = set()
    for meta in inventory["all"]:
        sha = meta["checkpoint_sha256"]
        if sha in seen:
            continue
        seen.add(sha)
        with np.load(meta["export"]) as a:
            if not np.array_equal(a["BK_r"], r.cpu()) or not np.array_equal(a["k"], k.cpu()):
                continue
            n = torch.from_numpy(np.exp(a["BK_log_N"][0])).cuda()
        c = base.InitialConstraints(r, n, obj)
        row = dict(meta, current_initial=c.audit(n), continuous_gamma=gamma_extrema_audit(r, n))
        row["initial_pass"] = row["current_initial"]["passed"] and row["continuous_gamma"]["passed"]
        records.append(row)
    records.sort(
        key=lambda d: (
            not d["initial_pass"],
            not bool(d["original_spectral"]),
            not bool(d["original_structure"]),
            d["original_HERA_chi2"],
        )
    )
    archive = Q / "network_selection_v1"
    if not archive.exists():
        shutil.copytree(Q / "network", archive)
    selected = records[:3]
    for i, meta in enumerate(selected, 1):
        out = Q / "network" / f"network_{i}"
        with np.load(meta["export"]) as a:
            np.savez_compressed(
                out / "input.npz",
                r=a["BK_r"],
                k=a["k"],
                N0=np.exp(a["BK_log_N"][0]),
                C2=float(a["C2"]),
            )
        evaluation = read(Path(meta["export"]).parent / "evaluation.json")
        meta["sigma0_GeVm2"] = evaluation["sigma0_GeVm2"]
        meta["HERA_fitted"] = True
        atomic_json(out / "source.json", meta)
    atomic_json(
        Q / "network/screen_all.json",
        dict(
            count=len(records),
            initial_pass=sum(a["initial_pass"] for a in records),
            records=records,
            selected=selected,
        ),
    )
    print(
        "SCREEN",
        len(records),
        sum(a["initial_pass"] for a in records),
        [(a["checkpoint"], a["C2"], a["initial_pass"]) for a in selected],
        flush=True,
    )


if __name__ == "__main__":
    run()
