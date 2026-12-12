"""High-budget production extensions with the exact common Y=2.8 prefix."""

import argparse
import time
from types import SimpleNamespace

import numpy as np
import torch
from multi_rapidity import (
    BASE,
    OLD,
    ROOT,
    H,
    M,
    R,
    atomic_json,
    digest,
    event,
    pt,
    read,
    rel,
    saved,
)
from restoration_long import extend

LONG = M / "long_rapidity_validation"
ARCHIVE = R / "long_rapidity_validation/step_13"


def restore_source():
    folder = LONG / "step_13_seed7"
    folder.mkdir(exist_ok=True)
    x = np.load(ARCHIVE / "trajectory.npz")
    p = saved(BASE, 500000, 7)
    z = np.load(p / "state.npz")
    prov = read(ARCHIVE / "provenance.json")
    assert prov["seed"] == 7 and prov["MC"] == 500000 and prov["C2"] == 0.77971565338098747
    assert np.array_equal(z["NrY"][:15], x["NrY"][:15])
    assert np.array_equal(z["y"][:15], x["y"][:15])
    assert np.array_equal(x["k"], np.load(p / "formal_spectra.npz")["k"])
    atomic_json(
        folder / "reuse.json",
        dict(
            source=rel(ARCHIVE),
            hashes={
                name: digest(ARCHIVE / name)
                for name in ["trajectory.npz", "audit.json", "spectrum.npz"]
            },
            exact_prefix=15,
            max_y3_endpoint_error=float(abs(x["NrY"][15] - z["NrY"][15]).max()),
            y3_coordinates=[float(x["y"][15]), float(z["y"][15])],
        ),
    )
    return ARCHIVE


def long_case(source, label, seed, *, destination=LONG, event=event):
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(4)
    d = saved(source, 500000, seed)
    r = pt(d / "state.pt")["r"]
    k = np.load(d / "formal_spectra.npz")["k"]
    cfg = read(H / "input_provenance.json")["formal_config"]
    bk = pt(d / "replay.pt").config
    assert bk.C2 == 0.77971565338098747 and bk.MCINTPOINTS == 500000
    run = SimpleNamespace(bk=bk, r=r.cuda(), rn=r.numpy(), kn=k, cfg=cfg)
    start = time.perf_counter()
    folder = destination / label
    if not (folder / "audit.json").exists():
        extend(
            run,
            source,
            label,
            out=destination,
            seed=seed,
            event=event,
            checkpoint=OLD if source == BASE else source,
        )
        event(
            "long_complete",
            label=label,
            seconds=time.perf_counter() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
        )
    state = pt(folder / "resume.pt")
    np.savez_compressed(
        folder / "importance_edges.npz",
        **{f"epoch_{i}": v.numpy() for i, v in state["grids"].items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["start", "final"])
    args = parser.parse_args()
    restore_source()
    if args.phase == "start":
        long_case(BASE, "step_13_seed59", 59)
    else:
        latest = sorted((M / "accepted_updates").glob("step_*.json"))[-1]
        for seed in (7, 59):
            long_case(ROOT / read(latest)["source"], latest.stem + f"_seed{seed}", seed)
