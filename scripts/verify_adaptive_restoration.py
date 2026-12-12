"""Audit the experiment from disk on CPU. Optional missing scan JVPs use CUDA. No BK execution."""

import argparse
import hashlib
import json
import time

import numpy as np
import torch
from adaptive_restoration import (
    CONFIGS,
    ROOT,
    START,
    H,
    R,
    atomic_json,
    base,
    digest,
    linear_audit,
    pt,
    read,
    rel,
    saved,
)


def hash_array(x):
    return hashlib.sha256(memoryview(x.contiguous().numpy()).cast("B")).hexdigest()


def save_sampling(path, bank, *, maxy=2.0, outputs=11):
    folder = path.parent
    replay = pt(path)
    record = read(folder / "record.json")
    assert json.loads(json.dumps(replay.metadata())) == record["replay"]
    assert replay.maxy == maxy and replay.method == "adaptive"
    assert replay.config.C2 == 0.77971565338098747
    key = (replay.seed, replay.config.MCINTPOINTS)
    assert key[::-1] in CONFIGS
    if key not in bank:
        engine = torch.quasirandom.SobolEngine(6, scramble=True, seed=replay.seed)
        bank[key] = engine.draw(key[1], dtype=torch.float64)
    epochs = {}
    edges = {}
    for i, epoch in replay.epochs.items():
        assert torch.equal(bank[key], epoch.points) and epoch.points.dtype == torch.float64
        assert epoch.edges.dtype == epoch.prepared.dtype == torch.float64
        edges[f"epoch_{i}"] = epoch.edges.numpy()
        epochs[i] = dict(
            prepared_sha256=hash_array(epoch.prepared), edges_sha256=epoch.fingerprint()
        )
    assert all(s.epoch in epochs and s.h > 0 for s in replay.steps)
    state = pt(folder / "state.pt")
    assert sum(s.output for s in replay.steps) + 1 == len(state["y"]) == outputs
    assert torch.equal(replay.r, state["r"])
    assert torch.equal(state["NrY"][0], state["N0"])
    f = folder / "state.npz"
    portable = np.load(f if f.exists() else folder / "portable_state.npz")
    for name in ("y", "NrY", "spectrum"):
        assert np.array_equal(state[name], portable[name])
        assert np.isfinite(portable[name]).all() and portable[name].dtype == np.float64
    formal = np.load(folder / "formal_spectra.npz")
    for method in ("Gauss24", "Gauss40"):
        assert formal[method].shape == (outputs, 8002)
        assert np.isfinite(formal[method]).all()
    if START in folder.parents:
        dest = R / "trust_region_scan" / "history_3" / folder.name
        dest.mkdir(exist_ok=True, parents=True)
        atomic_json(dest / "replay.json", record["replay"])
    else:
        dest = folder
    np.savez_compressed(dest / "importance_edges.npz", **edges)
    return dict(
        source=rel(folder),
        grids=rel(dest / "importance_edges.npz"),
        seed=key[0],
        mc=key[1],
        points_sha256=hash_array(bank[key]),
        epochs=epochs,
        steps=len(replay.steps),
        replay_sha256=digest(path),
        state_sha256=digest(folder / "state.pt"),
    )


def check_steps():
    prior = START
    steps = []
    for i, f in enumerate(sorted((R / "accepted_updates").glob("step_*.json")), 4):
        rec = read(f)
        assert rec["index"] == i and rec["parent"] == rel(prior) and rec["status"] == "accepted"
        folder = ROOT / rec["source"]
        assert "radial_ablation" not in folder.parts
        proposal = read(folder / "proposal.json")
        assert proposal["passed"] and proposal["audit"]["passed"] and proposal["extrema"]["passed"]
        assert proposal["dimension"] == 566 and proposal["kkt"]["bitwise_verified"]
        v = read(folder / "validation.json")
        assert v["status"] == "cross_validated" and len(v["checks"]) == 4
        data = np.load(folder / "candidate.npz")
        initial, final = data["N_before"], data["N_after"]
        assert initial.shape == (571,) and np.array_equal(initial, pt(prior / "accepted.pt")["N0"])
        assert data["mask"].sum() == 566 and not data["mask"][0]
        assert np.array_equal(initial[~data["mask"]], final[~data["mask"]])
        assert np.array_equal(final, pt(folder / "accepted.pt")["N0"])
        gb, ga = (pt(p / "after_gradients.pt") for p in (prior, folder))
        for key in ("gradient_N0", "gradient_logits"):
            assert np.array_equal(gb[key], data[key])
            assert np.array_equal(ga[key], np.load(folder / "after_gradients.npz")[key])
            assert ga[key].dtype == torch.float64 and torch.isfinite(ga[key]).all()
        np.testing.assert_allclose(
            -data["gradient_N0"] @ (final - initial), rec["predicted_N"], rtol=1e-12, atol=2e-17
        )
        for mc, seed in CONFIGS:
            check = v["checks"][f"{mc}_{seed}"]
            assert check["passed"] and check["formal"] and check["filon"] and check["y0"]
            src, dst = saved(prior, mc, seed), saved(folder, mc, seed)
            assert check["before"] == rel(src) and check["after"] == rel(dst)
            b, a = read(src / "record.json"), read(dst / "record.json")
            for key in ("metrics", "formal_metrics"):
                assert base.primary_improves(b[key], a[key])
                assert (
                    a[key]["by_y"][0]["strict_decrease_violations"]
                    == a[key]["by_y"][0]["below_floor"]
                    == 0
                )
            assert np.array_equal(pt(dst / "state.pt")["N0"], final)
            if (mc, seed) == CONFIGS[0]:
                assert a["metrics"]["focused"] == ga["record"]["loss"]
                assert b["metrics"]["focused"] - a["metrics"]["focused"] == rec["actual"] > 0
        steps.append(
            dict(
                step=i,
                after_gradient=digest(folder / "after_gradients.pt"),
                accepted=digest(folder / "accepted.pt"),
            )
        )
        prior = folder
    return steps


def verify():
    # PyTorch computes the first scrambled point in the default dtype at construction.
    torch.set_default_dtype(torch.float64)
    start = time.perf_counter()
    bank = {}
    replays = [save_sampling(saved(START, m, s) / "replay.pt", bank) for m, s in CONFIGS]
    replays.extend(
        save_sampling(p, bank)
        for p in sorted(R.rglob("replay.pt"))
        if (p.parent / "formal_spectra.npz").exists()
    )
    steps = check_steps()
    long_runs = {}
    for f in sorted((R / "long_rapidity_validation").glob("*/audit.json")):
        data = np.load(f.parent / "trajectory.npz")
        assert data["NrY"].shape == (51, 571) and np.all(np.diff(data["y"]) > 0)
        if f.parent.name != "original":
            state = pt(f.parent / "resume.pt")
            np.testing.assert_array_equal(data["NrY"], state["N"])
            np.savez_compressed(
                f.parent / "importance_edges.npz",
                **{f"epoch_{i}": v.numpy() for i, v in state["grids"].items()},
            )
        long_runs[f.parent.name] = digest(f.parent / "trajectory.npz")
    result = dict(
        steps=steps,
        replays=replays,
        long_runs=long_runs,
        sampling=(
            "torch.set_default_dtype(torch.float64) before construction, "
            "torch.quasirandom.SobolEngine(6, scramble=True, seed=seed).draw(mc, "
            "dtype=torch.float64), exact CPU equality with every epoch. RK steps in "
            "record.json."
        ),
        seconds=time.perf_counter() - start,
    )
    atomic_json(R / "performance/verification.json", result)
    print(
        f"Verified {len(steps)} accepted steps, {len(replays)} closed replays and "
        f"{len(long_runs)} long trajectories."
    )


def scan_linear_audit():
    """Backfill only missing initial JVP records from the first radius scan."""
    dest = R / "trust_region_scan/linear_audit.json"
    if dest.exists():
        return
    start = time.perf_counter()
    r, n, _, _, _, obj, model = base.setup(H)
    geometry = base.InitialConstraints(r, n, obj)
    states = {}
    for m in [1, 2, 4, 8, 16]:
        folder = dest.parent / f"x{m}"
        rec = read(folder / "proposal.json")
        if "all_rows_linear" in rec:
            states[m] = rec["all_rows_linear"]
            continue
        z = np.load(folder / "candidate.npz")
        with torch.no_grad():
            model.logits.copy_(torch.from_numpy(z["logits_before"]).cuda())
            assert np.array_equal(model().cpu().numpy(), z["N_before"])
        p = torch.from_numpy(z["projected"]).cuda()
        states[m] = linear_audit(model, geometry, p, read(folder / "qp.json"))
    atomic_json(
        dest,
        dict(
            rows=states,
            seconds=time.perf_counter() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )
    print(f"Verified linearization of {len(states)} scanned directions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-linear", action="store_true")
    if parser.parse_args().scan_linear:
        scan_linear_audit()
    else:
        verify()
