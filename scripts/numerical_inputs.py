"""Read-only selection of archived accepted and rejected grid amplitudes."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "results/physical_amplitude_restoration"
Q = ROOT / "results/numerical_margin_restoration"
D = Q / "precision"
BR = P / "branches/selected"
SITES = (4415, 4475, 4476, 5713, 6396, 7595)


def sources():
    paths = {
        f"step_{i}": ROOT / json.loads((BR / f"accepted/step_{i}.json").read_text())["source"]
        for i in range(33, 37)
    }
    paths["independent399"] = P / "diagnostics/inward/step_33/probe"
    paths.update(
        {
            f"reject_{i}_{j:02d}": BR / f"step_{i}/try_{j:02d}"
            for i, j in [(34, 7), (35, 0)] + [(36, j) for j in range(1, 6)]
        }
    )
    paths["reject_34_00"] = P / "diagnostics/qp_failures/selected/step_34/try_00"
    return paths


def inputs(paths=None):
    if paths is None:
        paths = sources()
    states = []
    a = np.load(sources()["step_36"] / "mc100000_seed7/formal_spectra.npz")
    k = a["k"]
    r = np.load(sources()["step_36"] / "candidate.npz")["r"]
    for path in paths.values():
        if (path / "candidate.npz").exists():
            p = np.load(path / "candidate.npz")
            np.testing.assert_array_equal(r, p["r"])
            states.append(p["N_after"])
        else:
            states.append(np.load(path / "replay.npz")["N0"])
    return r, k, np.stack(states)
