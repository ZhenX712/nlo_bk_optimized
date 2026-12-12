"""CPU audit of adaptive replay, the accepted chain, independent spectra and support."""

import time
from types import SimpleNamespace

import numpy as np
import torch
from multi_analysis import chain, series
from multi_rapidity import (
    BASE,
    CONFIGS,
    OLD,
    ROOT,
    STEP,
    H,
    M,
    atomic_json,
    audit,
    digest,
    event,
    pt,
    read,
    rel,
    saved,
)
from multi_rapidity_search import changed_support, policy
from verify_adaptive_restoration import save_sampling
from verify_constrained_candidates import gamma_extrema_audit


def cpu_objective(k, cfg):
    scale = (0.01 / (1 + (k / 2).square()).square()).clamp_min(1e-9)
    return SimpleNamespace(
        k=k, config=cfg, scale=scale, slope_scale=((scale[:-1] + scale[1:]) * 0.5).clamp_min(1e-8)
    )


def verify():
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    start = time.perf_counter()
    paths = chain()
    previous = BASE
    restored = read(BASE / "proposal.json")
    for name, h in restored["checksums"].items():
        assert digest(ROOT / name) == h
    assert restored["restored_step"] == STEP and not restored["old_y2_gradient_used_for_search"]
    cfg = read(H / "input_provenance.json")["formal_config"]
    z0 = pt(OLD / "accepted.pt")
    k = z0["k"]
    obj = cpu_objective(k, cfg)
    assert len(k) == 8002
    sampling = []
    bank = {}
    for file in sorted(M.rglob("replay.pt")):
        if (file.parent / "audit.json").exists():
            sampling.append(save_sampling(file, bank, maxy=3.0, outputs=16))
    atomic_json(M / "analysis/sampling.json", sampling)
    verification = []
    for step, p in paths.items():
        a = pt((OLD if step == 13 else p) / "accepted.pt")
        z = np.load(p / "candidate.npz")
        mask = z["mask"]
        assert int(mask.sum()) == 566 and len(mask) == 571 and not mask[0]
        assert (
            pt(saved(OLD, *CONFIGS[0]) / "replay.pt").config.C2 if step == 13 else a["C2"]
        ) == 0.77971565338098747
        assert np.array_equal(a["N0"], z["N_after"]) and np.array_equal(a["logits"], z["logits"])
        assert torch.equal(a["N0"][~mask], z0["N0"][~mask])
        assert gamma_extrema_audit(a["r"], a["N0"])["passed"]
        assert bool((torch.diff(a["N0"]) >= 0).all())
        assert read(p / "proposal.json")["audit"]["passed"]
        g = np.load(p / "gradients/joint.npz")
        assert float(g["value"]) == series(p)["joint"]
        for name in ("N0", "logits"):
            assert g[name].dtype == np.float64 and np.isfinite(g[name]).all()
        if step > 13:
            index = read(M / f"accepted_updates/step_{step:02d}.json")
            v = read(p / "validation.json")
            assert index["status"] == "accepted" and index["parent"] == rel(previous)
            assert v["status"] == "cross_validated" and len(v["checks"]) == 4
            assert v["parent"] == index["parent"] and read(p / "design.json")["metric"] == "A"
            assert np.array_equal(a["gradient_N0"], g["N0"]) and np.array_equal(
                a["gradient_logits"], g["logits"]
            )
            assert np.array_equal(z["N_before"], np.load(previous / "candidate.npz")["N_after"])
            assert np.array_equal(z["gradient_N0"], np.load(previous / "gradients/joint.npz")["N0"])
            assert np.isclose(
                -z["gradient_logits"][mask] @ z["projected"],
                index["predicted"],
                rtol=1e-12,
                atol=1e-18,
            )
            assert read(p / "proposal.json")["passed"] and read(p / "kkt.json")["bitwise_verified"]
            assert index["actual"] > 0 and index["rho"] >= 0.5
        for mc, seed in CONFIGS:
            folder = saved(p, mc, seed)
            data = np.load(folder / "state.npz")
            assert np.array_equal(data["N0"], a["N0"])
            assert np.array_equal(data["NrY"][0], a["N0"])
            official = np.load(folder / "formal_spectra.npz")
            assert np.array_equal(official["k"], k)
            assert np.array_equal(official["y"], data["y"])
            for name, arr in [
                ("Filon", data["spectrum"]),
                ("Gauss24", official["Gauss24"]),
                ("Gauss40", official["Gauss40"]),
            ]:
                measured = audit(torch.from_numpy(arr), torch.from_numpy(data["y"]), obj)
                orig = series(p, mc, seed, name)
                for key in ("negative_points", "below_floor", "joint", "low_shape", "maximum"):
                    np.testing.assert_allclose(measured[key], orig[key], rtol=1e-10, atol=1e-17)
                assert measured["by_y"][0]["strict_decrease_violations"] == 0
                assert not measured["by_y"][0]["below_floor"]
                if step > 13:
                    c = v["checks"][f"{mc}_{seed}"]
                    assert c["passed"] and c["methods"][name]["passed"]
                    prv = saved(previous, mc, seed)
                    assert c["before"] == rel(prv) and c["after"] == rel(folder)
                    assert not policy(series(previous, mc, seed, name), measured)[0]
                    assert not any(changed_support(prv, folder, name, obj).values())
        # Keep a portable, content-addressed checkpoint alongside the local
        # PyTorch object. The gradient is always the post-update Y=3 VJP.
        qp_path = OLD if step == 13 else p
        radius = STEP["next_radius"] if step == 13 else index["next_radius"]
        files = [
            p / "candidate.npz",
            p / "proposal.json",
            p / "gradients/joint.npz",
            qp_path / "qp.json",
            qp_path / "qp.working_qp.npz",
            qp_path / "kkt.json",
            qp_path / "extra_log_r.npy",
            H / "input_provenance.json",
        ]
        files += sorted((p / "gradients").glob("*.npz"))
        for mc, seed in CONFIGS:
            folder = saved(p, mc, seed)
            files.extend(
                folder / name
                for name in (
                    "state.npz",
                    "formal_spectra.npz",
                    "record.json",
                    "importance_edges.npz",
                    "audit.json",
                )
            )
        if step > 13:
            files.extend(
                [
                    p / "design.json",
                    p / "validation.json",
                    M / f"accepted_updates/step_{step:02d}.json",
                ]
            )
        manifest = dict(
            step=step,
            maxy=3.0,
            primary=[100000, 7],
            C2=0.77971565338098747,
            initial_and_logits=rel(p / "candidate.npz"),
            gradient=rel(p / "gradients/joint.npz"),
            qp_from_step=step,
            qp_horizon=2 if step == 13 else 3,
            next_radius=radius,
            sampling_index=rel(M / "analysis/sampling.json"),
            sha256={rel(f): digest(f) for f in dict.fromkeys(files)},
        )
        atomic_json(p / "checkpoint.json", manifest)
        verification.append(
            dict(
                step=step,
                checkpoint=digest((OLD if step == 13 else p) / "accepted.pt"),
                source=rel(p),
                gradient=digest(p / "gradients/joint.npz"),
                configs=len(CONFIGS),
                per_config_methods=3,
            )
        )
        previous = p
    status = dict(
        verified=verification,
        seconds=time.perf_counter() - start,
        replay_files=len(sampling),
        sobol_banks=len(bank),
        accepted=len(paths) - 1,
    )
    atomic_json(M / "analysis/verified.json", status)
    event(
        "disk_verified", replays=len(sampling), accepted=len(paths) - 1, seconds=status["seconds"]
    )


if __name__ == "__main__":
    verify()
