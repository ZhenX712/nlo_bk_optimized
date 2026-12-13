"""Seal the local step 36 including replay objects, separately from experimental work."""

import json
import shutil
import time

import numpy as np
import torch
from physical_amplitude import CONFIGS, ROOT, H, P, atomic_json, digest, pt, read, rel, saved
from physical_long import check

Q = ROOT / "results/numerical_margin_restoration"
SOURCE = ROOT / read(P / "branches/selected/accepted/step_36.json")["source"]
PROBE = P / "diagnostics/inward/step_33/probe"
ARCHIVE = Q / "formal-window-passed"
BASE_COMMIT = "be2186f75804e3bfdd99a05f399a1c3f10161d43"


def log(name, **kw):
    rec = json.dumps(dict(event=name, t=time.time(), **kw), allow_nan=False)
    print(rec, flush=True)
    (Q / "performance").mkdir(exist_ok=True, parents=True)
    with (Q / "performance/events.jsonl").open("a") as f:
        f.write(rec + "\n")


def verify(root=ARCHIVE):
    hashes = read(root / "manifest.json")["sha256"]
    assert all(digest(root / file) == sha for file, sha in hashes.items())
    assert set(hashes) == {
        str(f.relative_to(root))
        for f in root.rglob("*")
        if f.is_file() and f != root / "manifest.json"
    }
    log("seal_verified", files=len(hashes), sha256=digest(root / "manifest.json"))


def seal():
    if ARCHIVE.exists():
        return verify()
    tmp = Q / ".staging36"
    tmp.mkdir(parents=True, exist_ok=False)
    meta = read(SOURCE / "checkpoint.json")
    assert meta["step"] == 36 and meta["metric"] == "B"
    assert all(digest(ROOT / f) == sha for f, sha in meta["sha256"].items())
    assert digest(SOURCE / "accepted.pt") == meta["checkpoint"]
    a = pt(SOURCE / "accepted.pt")
    assert a["C2"] == 0.77971565338098747 and a["maxy"] == 3.0
    assert a["r"].numel() == 571 and a["k"].numel() == 8002
    grad = np.load(SOURCE / "gradients/joint.npz")
    z = np.load(SOURCE / "candidate.npz")
    for key, val in [
        ("N0", z["N_after"]),
        ("logits", z["logits"]),
        ("gradient_N0", grad["N0"]),
        ("gradient_logits", grad["logits"]),
    ]:
        np.testing.assert_array_equal(a[key], val)
    assert z["mask"].sum() == 566
    for mc, seed in CONFIGS:
        d = saved(SOURCE, mc, seed)
        assert torch.equal(pt(d / "state.pt")["NrY"][0], a["N0"])
        assert pt(d / "replay.pt").seed == seed
    shutil.copytree(SOURCE, tmp / "short")
    for f in (H / "input_provenance.json", P / "analysis/sampling.json"):
        shutil.copy2(f, tmp / f.name)
    np.savez_compressed(
        tmp / "step36.npz",
        mask=z["mask"],
        **{
            x: a[x]
            for x in (
                "N0",
                "logits",
                "gradient_N0",
                "gradient_logits",
                "C2",
                "r",
                "k",
                "next_radius",
            )
        },
    )
    for seed in (7, 59):
        d = P / "long_rapidity_validation" / f"selected_36_seed{seed}"
        old = read(d.with_suffix(".json"))
        assert all(check(d, SOURCE, seed)[k] == v for k, v in old.items() if k != "reused")
        assert all(
            m["formal_pass"] and m["negative"] and m["strict"] for m in old["methods"].values()
        )
        shutil.copytree(d, tmp / d.name)
        shutil.copy2(d.with_suffix(".json"), tmp / (d.name + ".json"))
    atomic_json(
        tmp / "manifest.json",
        dict(
            base_commit=BASE_COMMIT,
            source=rel(SOURCE),
            step=36,
            formal_window_pass=True,
            all_y_positive=False,
            all_y_strict=False,
            HERA_refit=False,
            historical_acceptance_gate=False,
            full_replay_local_only=True,
            sha256={
                str(f.relative_to(tmp)): digest(f) for f in sorted(tmp.rglob("*")) if f.is_file()
            },
        ),
    )
    verify(tmp)
    tmp.rename(ARCHIVE)


if __name__ == "__main__":
    seal()
