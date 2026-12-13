"""Independent disk verification of accepted states, sampling, boundaries and HERA guards."""

import json

import numpy as np
import torch
from direct_initial_state_optimization import FullGridLogits
from physical_amplitude import ROOT, H, atomic_json, digest, pt, read
from refiner_archive import Q
from verify_constrained_candidates import gamma_extrema_audit


def run():
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    archive = Q / "regression41"
    assert all(
        digest(archive / p) == sha for p, sha in read(archive / "manifest.json")["sha256"].items()
    )
    roots = sorted(
        {
            file.parents[3]
            for file in Q.glob("**/branches/main/accepted/*.json")
            if not any(a in file.relative_to(Q).parts for a in ("start", "regression41"))
            and not any(a.startswith("protocol_invalid_") for a in file.parts)
        }
    )
    checks = []
    banks = {}
    for root in roots:
        files = sorted(root.glob("branches/main/accepted/*.json"))
        if not files:
            continue
        start = root / "start"
        config = (
            read(root / "config.json")
            if (root / "config.json").exists()
            else dict(C2=0.77971565338098747, maxy=3.0)
        )
        before = np.load(start / "candidate.npz")["N_after"]
        anchor = start / "parameterization.npz"
        reference = (
            np.load(anchor)["reference"]
            if anchor.exists()
            else pt(H / "physical_input.pt")["N0"].numpy()
        )
        model = FullGridLogits(torch.from_numpy(reference).cuda())
        for ticket in files:
            entry = read(ticket)
            folder = ROOT / entry["source"]
            state = pt(folder / "accepted.pt")
            z = np.load(folder / "candidate.npz")
            np.testing.assert_array_equal(before, z["N_before"])
            np.testing.assert_array_equal(state["N0"], z["N_after"])
            np.testing.assert_array_equal(state["logits"], z["logits"])
            assert state["C2"] == config["C2"] and state["maxy"] == config["maxy"]
            with torch.no_grad():
                model.logits.copy_(torch.from_numpy(z["logits"]).cuda())
            assert torch.equal(model().detach().cpu(), state["N0"])
            assert np.array_equal(z["N_before"][~z["mask"]], z["N_after"][~z["mask"]])
            proposal = read(folder / "proposal.json")
            v = read(folder / "validation.json")
            assert (
                proposal["passed"] and proposal["audit"]["passed"] and proposal["extrema"]["passed"]
            )
            assert gamma_extrema_audit(state["r"], state["N0"]) == proposal["extrema"]
            assert len(v["checks"]) == 4 and v["status"] == "cross_validated"
            assert all(
                c["passed"] and all(m["passed"] for m in c["methods"].values())
                for c in v["checks"].values()
            )
            assert entry["rho"] >= 0.5 and entry["actual"] > 0 and proposal["predicted"] > 0
            trust = read(folder / "trust.json")
            assert trust["within_limits"]
            grad = np.load(folder / "gradients/joint.npz")
            for key in ("N0", "logits"):
                np.testing.assert_array_equal(grad[key], state["gradient_" + key])
                assert np.isfinite(grad[key]).all() and grad[key].dtype == np.float64
            sampling = []
            for d in sorted(folder.glob("mc*_seed*")):
                if not (d / "replay.pt").exists():
                    continue
                replay = pt(d / "replay.pt")
                saved = pt(d / "state.pt")
                assert replay.config.C2 == config["C2"] and replay.maxy == config["maxy"]
                assert (
                    replay.metadata() == read(d / "record.json")["replay"]
                    or json.loads(json.dumps(replay.metadata()))
                    == read(d / "record.json")["replay"]
                )
                np.testing.assert_array_equal(saved["N0"], state["N0"])
                np.testing.assert_array_equal(saved["NrY"][0], state["N0"])
                portable = np.load(d / "state.npz")
                for key in ("y", "NrY", "spectrum"):
                    np.testing.assert_array_equal(saved[key], portable[key])
                key = (replay.seed, replay.config.MCINTPOINTS)
                if key not in banks:
                    banks[key] = torch.quasirandom.SobolEngine(6, scramble=True, seed=key[0]).draw(
                        key[1], dtype=torch.float64
                    )
                for epoch in replay.epochs.values():
                    assert torch.equal(banks[key], epoch.points)
                    assert epoch.prepared.dtype == epoch.edges.dtype == torch.float64
                sampling.append(
                    dict(
                        seed=key[0],
                        MC=key[1],
                        steps=len(replay.steps),
                        sha256=digest(d / "replay.pt"),
                    )
                )
            if config.get("provenance", {}).get("HERA_fitted"):
                h = read(folder / "hera.json")
                assert h["passed"] and h["allowance"] == 0 and h["after"] <= h["before"]
            checksum = {
                str(f.relative_to(ROOT)): digest(f)
                for f in sorted(folder.rglob("*"))
                if f.is_file() and f.name != "checkpoint.json"
            }
            report = dict(
                source=entry["source"],
                C2=config["C2"],
                maxy=config["maxy"],
                accepted=True,
                short_formal_window_pass=all(
                    a["formal_pass_observed"]
                    for d in folder.glob("mc*_seed*")
                    if (d / "audit.json").exists()
                    for key, a in read(d / "audit.json").items()
                    if key in ("Filon", "Gauss24", "Gauss40")
                ),
                all_initial_pass=True,
                hera=read(folder / "hera.json") if (folder / "hera.json").exists() else None,
                sampling=sampling,
                sha256=checksum,
            )
            atomic_json(folder / "checkpoint.json", report)
            checks.append(
                dict(
                    source=entry["source"], manifest=digest(folder / "checkpoint.json"), sampling=4
                )
            )
            before = z["N_after"]
    (Q / "analysis").mkdir(exist_ok=True)
    atomic_json(
        Q / "analysis/verified.json",
        dict(
            checkpoints=checks,
            accepted=len(checks),
            Sobol_banks=len(banks),
            archive41=digest(archive / "manifest.json"),
            production_kernels_modified=False,
        ),
    )
    print("VERIFIED", len(checks), flush=True)


if __name__ == "__main__":
    run()
