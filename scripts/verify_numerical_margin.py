"""Recheck the accepted chain, all spectra, protected supports and replay objects on disk."""

import time

import numpy as np
import torch
from adjacent_spectrum import denominator
from numerical_archive import ARCHIVE, SOURCE, Q, log, verify
from numerical_run import INDEPENDENT
from physical_amplitude import (
    CONFIGS,
    METHODS,
    ROOT,
    H,
    atomic_json,
    digest,
    pt,
    read,
    rel,
    saved,
    spectrum,
)
from physical_long import check
from verify_adaptive_restoration import save_sampling
from verify_multi_rapidity import cpu_objective
from verify_physical_amplitude import check_step


def chain():
    entries = []
    prior = SOURCE
    for i, f in enumerate(sorted((Q / "branches/main/accepted").glob("step_*.json")), 37):
        entry = read(f)
        p = ROOT / entry["source"]
        assert entry["parent"] == rel(prior) and entry["index"] == i
        assert entry["status"] == "accepted" and entry == read(p / "acceptance.json")
        assert entry["metric"] == "B" and entry["actual"] > 0
        assert read(p / "design.json")["damping"] == 0.001
        mp = read(p / "precision/verdict.json")
        assert sorted(map(int, mp)) == read(p / "margins.json")["review_indices"]
        assert all(x["status"] == "decreasing" for x in mp.values())
        entries.append(entry)
        prior = p
    return entries


def check_long(source, label):
    for seed in (7, 59):
        d = Q / "long_rapidity_validation" / f"{label}_seed{seed}"
        new = check(d, source, seed)
        record = read(d.with_suffix(".json"))
        assert new["sha256"] == record["sha256"]
        for key, stats in new["methods"].items():
            assert all(record["methods"][key][a] == b for a, b in stats.items() if a != "changes")


def run(final):
    verify()
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    start = time.monotonic()
    orig = pt(SOURCE / "accepted.pt")
    obj = cpu_objective(orig["k"], read(H / "input_provenance.json")["formal_config"])
    out = Q / "analysis"
    out.mkdir(exist_ok=True)
    samples = []
    bank = {}
    states = []
    entries = chain()
    folders = [INDEPENDENT, *sorted((Q / "branches/main").glob("step_*/try_*"))]
    for p in folders:
        for f in sorted(p.glob("mc*/replay.pt")):
            if (f.parent / "audit.json").exists():
                samples.append(save_sampling(f, bank, maxy=3.0, outputs=16))
        if final:
            assert (
                sum(
                    (p / x).exists()
                    for x in ["acceptance.json", "interrupted.json", "rejection.json"]
                )
                == 1
            ), rel(p)
    atomic_json(out / "sampling.json", samples)
    for entry in [read(INDEPENDENT / "acceptance.json"), *entries]:
        p = ROOT / entry["source"]
        previous = ROOT / entry["parent"]
        record = check_step(entry, previous, p, orig, obj, root=Q)
        manifest = read(p / "checkpoint.json")
        assert all(digest(ROOT / f) == sha for f, sha in manifest["sha256"].items())
        for mc, seed in CONFIGS:
            for method in METHODS:
                data = read(saved(p, mc, seed) / "audit.json")[method]
                assert all(not data["by_y"][i]["below_floor"] for i in (0, 10, 15))
                assert all(not x["strict_decrease_violations"] for x in data["by_y"][:6])
                s = spectrum(p, mc, seed, method)
                assert (np.diff(s[0]) / denominator(orig["k"].numpy()) + 1e-4 <= 0).all()
        states.append(record)
    if final:
        check_long(INDEPENDENT, "independent399")
        if entries:
            check_long(ROOT / entries[-1]["source"], f"step_{entries[-1]['index']}")
    result = dict(
        final=final,
        seconds=time.monotonic() - start,
        steps=len(entries),
        control_and_main=states,
        replays=len(samples),
        banks=len(bank),
        seal=digest(ARCHIVE / "manifest.json"),
    )
    atomic_json(out / "verified.json", result)
    log(
        "verified",
        accepted=len(entries),
        replays=len(samples),
        seconds=result["seconds"],
        final=final,
    )


if __name__ == "__main__":
    import sys

    run("--final" in sys.argv)
