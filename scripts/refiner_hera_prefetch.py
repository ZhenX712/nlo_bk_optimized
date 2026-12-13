"""Precompute real HERA baselines without loading another GPU Filon plan."""

import os
from dataclasses import replace

import numpy as np
import torch
from physical_amplitude import atomic_json, pt, read
from refiner_archive import SOURCE, Q
from refiner_hera import DirectHERA

if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    bk = pt(SOURCE / "mc100000_seed7/replay.pt").config
    for i in (1, 2, 3):
        owner = Q / f"network/network_{i}/direct_HERA"
        owner.mkdir(exist_ok=True)
        atomic_json(owner / "prefetch_owner.json", dict(pid=os.getpid()))
    for i in (1, 2, 3):
        folder = Q / f"network/network_{i}"
        source = read(folder / "source.json")
        a = np.load(folder / "input.npz")
        r, n = [torch.from_numpy(a[k]).cuda() for k in ("r", "N0")]
        try:
            value = DirectHERA(r, replace(bk, C2=source["C2"]), source, folder / "direct_HERA")(n)
            atomic_json(folder / "HERA_baseline.json", dict(total_chi2=value, allowance=0.0))
            print("HERA_BASELINE", i, value, flush=True)
        except Exception as exc:
            atomic_json(folder / "HERA_prefetch_failure.json", dict(error=repr(exc)))
            print("HERA_FAILURE", i, repr(exc), flush=True)
