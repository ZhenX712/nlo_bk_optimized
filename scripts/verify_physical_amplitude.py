"""CPU checks of checkpoints, independent spectra and shared protocol prefixes."""

import time

import numpy as np
import torch
from multi_analysis import series
from multi_rapidity import audit
from multi_rapidity_search import changed_support, policy
from physical_amplitude import (
    BASE,
    CONFIGS,
    METHODS,
    ROOT,
    START,
    H,
    P,
    atomic_json,
    base,
    digest,
    log,
    pt,
    read,
    rel,
    saved,
    spectrum,
)
from physical_protocols import entries
from physical_search import caps, check_limits, shape_checks
from verify_adaptive_restoration import save_sampling
from verify_constrained_candidates import gamma_extrema_audit
from verify_multi_rapidity import cpu_objective


def check_step(entry, previous, p, original, obj, *, root=P):
    a = pt(p / "accepted.pt")
    val = read(p / "validation.json")
    prop = read(p / "proposal.json")
    trust = read(p / "trust.json")
    z = np.load(p / "candidate.npz")
    mask = z["mask"]
    old = np.load(previous / "candidate.npz")
    assert int(mask.sum()) == 566 and len(mask) == 571 and not mask[0]
    assert a["C2"] == 0.77971565338098747 and a["maxy"] == 3.0
    assert np.array_equal(z["N_before"], old["N_after"]) and np.array_equal(
        z["logits_before"], old["logits"]
    )
    assert np.array_equal(a["N0"], z["N_after"]) and np.array_equal(a["logits"], z["logits"])
    assert torch.equal(a["N0"][~mask], original["N0"][~mask]) and torch.equal(a["k"], original["k"])
    assert torch.equal(a["r"], original["r"]) and bool((torch.diff(a["N0"]) >= 0).all())
    assert gamma_extrema_audit(a["r"], a["N0"]) == prop["extrema"] and prop["extrema"]["passed"]
    assert prop["passed"] and prop["audit"]["passed"] and read(p / "kkt.json")["bitwise_verified"]
    assert (
        val["status"] == "cross_validated"
        and len(val["checks"]) == 4
        and val["parent"] == rel(previous)
    )
    assert (
        entry["rho"] >= 0.5
        and entry["actual"] > 0
        and trust["within_limits"]
        and a["trust"] == trust
    )
    assert entry["next_radius"] == a["next_radius"]
    g = np.load(p / "gradients/joint.npz")
    for key in ("N0", "logits"):
        assert np.isfinite(g[key]).all() and g[key].dtype == np.float64
        assert np.array_equal(g[key], a["gradient_" + key])
        assert np.array_equal(z["gradient_" + key], np.load(previous / "gradients/joint.npz")[key])
    assert float(g["value"]) == series(p)["joint"]
    np.testing.assert_allclose(
        -z["gradient_logits"][mask] @ z["projected"], entry["predicted"], rtol=1e-12, atol=1e-18
    )
    physical = np.load(p / "physical.npz")
    np.testing.assert_array_equal(physical["Jdu"], z["jacobian"][mask] * z["projected"])
    np.testing.assert_array_equal(physical["delta_N"], z["N_after"] - z["N_before"])
    np.testing.assert_array_equal(physical["relative"], physical["delta_N"] / z["N_before"])
    for field in ("du", "Jdu", "delta_N", "relative", "delta_log_N"):
        for norm, suffix in [(2, "L2"), (np.inf, "Linf")]:
            np.testing.assert_allclose(
                np.linalg.norm(physical[field], norm), trust[field + "_" + suffix], rtol=1e-13
            )
    files = [
        H / "input_provenance.json",
        p / "extra_log_r.npy",
        *sorted((p / "gradients").glob("*.npz")),
    ]
    files.extend(
        p / x
        for x in (
            "candidate.npz",
            "design.json",
            "proposal.json",
            "physical.npz",
            "trust.json",
            "validation.json",
            "qp.json",
            "qp.working_qp.npz",
            "kkt.json",
            "acceptance.json",
            "initial_gauss.npz",
        )
    )
    for mc, seed in CONFIGS:
        folder = saved(p, mc, seed)
        before = saved(previous, mc, seed)
        check = val["checks"][f"{mc}_{seed}"]
        assert check["passed"] and check["before"] == rel(before) and check["after"] == rel(folder)
        data = np.load(folder / "state.npz")
        formal = np.load(folder / "formal_spectra.npz")
        assert np.array_equal(data["N0"], a["N0"]) and np.array_equal(data["NrY"][0], a["N0"])
        assert np.array_equal(formal["k"], a["k"]) and np.array_equal(formal["y"], data["y"])
        if (mc, seed) == CONFIGS[0]:
            for key in ("NrY", "spectrum", "y"):
                assert np.array_equal(data[key], a[key])
        for method in METHODS:
            new = torch.from_numpy(spectrum(p, mc, seed, method))
            prior = torch.from_numpy(spectrum(previous, mc, seed, method))
            measured = audit(new, torch.from_numpy(data["y"]), obj)
            old = series(previous, mc, seed, method)
            orig = series(p, mc, seed, method)
            for key in ("negative_points", "below_floor", "joint", "low_shape", "maximum"):
                np.testing.assert_allclose(measured[key], orig[key], rtol=1e-10, atol=1e-17)
            assert check["methods"][method]["passed"] and not policy(old, measured)[0]
            assert not any(changed_support(before, folder, method, obj).values())
            assert (
                not measured["by_y"][0]["below_floor"]
                and not measured["by_y"][1]["strict_decrease_violations"]
            )
            ss, tt = [base.strict_slope_residuals(s[:8], obj) for s in (prior, new)]
            assert not shape_checks(old, measured, ss, tt)[0]
            assert not bool(((tt > 0) & (ss <= 0)).any()) and not bool(
                ((torch.diff(new[:8]) > 0) & (torch.diff(prior[:8]) <= 0)).any()
            )
        files.extend(
            folder / x
            for x in (
                "state.npz",
                "formal_spectra.npz",
                "record.json",
                "audit.json",
                "importance_edges.npz",
            )
        )
    report = dict(
        step=entry["index"],
        branch=entry["branch"],
        source=rel(p),
        parent=rel(previous),
        maxy=3.0,
        primary=CONFIGS[0],
        C2=a["C2"],
        next_radius=a["next_radius"],
        metric=trust["metric"],
        sampling_index=rel(root / "analysis/sampling.json"),
        checkpoint=digest(p / "accepted.pt"),
        sha256={rel(f): digest(f) for f in files},
    )
    atomic_json(p / "checkpoint.json", report)
    return dict(
        source=rel(p), file=digest(p / "checkpoint.json"), accepted_state=report["checkpoint"]
    )


def verify():
    t = time.perf_counter()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    original = pt(START / "accepted.pt")
    assert digest(START / "accepted.pt") == read(BASE / "confirmation.json")["checkpoint"]
    obj = cpu_objective(original["k"], read(H / "input_provenance.json")["formal_config"])
    bank = {}
    sampling = [
        save_sampling(f, bank, maxy=3.0, outputs=16)
        for f in sorted(P.rglob("replay.pt"))
        if (f.parent / "audit.json").exists()
    ]
    atomic_json(P / "analysis/sampling.json", sampling)
    verified = []
    aliases = []
    for branch in sorted((P / "branches").iterdir()):
        name = branch.name
        previous = START
        idx = 23
        if name == "selected":
            sel = read(P / "selection.json")
            previous = ROOT / sel["source"]
            idx = sel["index"]
        for entry in entries(name):
            idx += 1
            p = ROOT / entry["source"]
            assert (
                entry["status"] == "accepted"
                and entry["index"] == idx
                and entry["parent"] == rel(previous)
            )
            trust = read(p / "trust.json")
            assert (
                max(check_limits(trust, entry["radius"], entry["metric"], caps(name)).values())
                <= 1.0
            )
            if "reused" in entry:
                src = read(ROOT / entry["reused"])
                assert all(src[k] == entry[k] for k in src if k != "branch")
                aliases.append([name, idx, rel(p)])
            else:
                assert read(p / "acceptance.json") == entry
                verified.append(check_step(entry, previous, p, original, obj))
            previous = p
    for folder in sorted((P / "branches").glob("*/step_*/try_*")):
        rejected = (
            folder.parents[1] / "rejected" / (folder.parent.name + "_" + folder.name + ".json")
        )
        status = [(folder / n).exists() for n in ("interrupted.json", "acceptance.json")]
        assert sum(status + [rejected.exists()]) == 1, rel(folder)
    result = dict(
        verified=verified,
        shared=aliases,
        unique=len(verified),
        replays=len(sampling),
        sobol_banks=len(bank),
        seconds=time.perf_counter() - t,
    )
    atomic_json(P / "analysis/verified.json", result)
    log("verified_disk", unique=len(verified), replays=len(sampling), seconds=result["seconds"])


if __name__ == "__main__":
    verify()
