"""Independent strict branch after the positivity job, then real network transfers."""

from dataclasses import replace

from physical_amplitude import H, atomic_json, base, read
from refiner_archive import Q
from refiner_hera import DirectHERA

from nlo_torch.spectral_refiner import RefinerConfig, SpectralRefiner, load_initial_state


def run():
    r, n, k, bk, physics, obj, model = base.setup(H)
    for number in (1, 2, 3):
        path = Q / "network" / f"network_{number}"
        failure = path / "failed.json"
        if (
            failure.exists()
            and "Smoothness requires independently confirmed" in read(failure)["error"]
        ):
            failure.rename(path / "failed_uncertified_smoothness_before_fix.json")
            original = path / "refinement/failure.json"
            if original.exists():
                original.rename(path / "refinement/failure_uncertified_smoothness_before_fix.json")
        if (path / "transfer.json").exists() or (path / "failed.json").exists():
            continue

        meta = read(path / "source.json")
        data = load_initial_state(path / "input.npz")
        c = RefinerConfig(
            output=path / "refinement",
            physics=physics,
            bk=replace(bk, C2=meta["C2"]),
            objective="auto",
            maxy=3.4,
            updates=3,
            attempts=3,
            hera_allowed_increase=0.0,
            provenance={**meta, "HERA_fitted": True},
        )
        try:
            c.hera_evaluator = DirectHERA(data["r"], c.bk, meta, path / "direct_HERA")
            f = SpectralRefiner(data["r"], data["k"], c, plan=obj.plan)
            res = f.refine(data["N0"])
            accepted = [a for a in res.history if a["status"] == "accepted"]
            guards = [read(base.ROOT / a["source"] / "hera.json") for a in accepted]
            atomic_json(
                path / "transfer.json",
                dict(
                    status=res.status,
                    accepted=len(accepted),
                    objective=read(c.output / "result.json")["objective"],
                    HERA_preserved=bool(guards)
                    and all(a["passed"] and a["after"] <= a["before"] for a in guards),
                    HERA_checks=guards,
                ),
            )
        except Exception as exc:
            atomic_json(path / "failed.json", dict(error=repr(exc), HERA_preserved=False))
            c.output.mkdir(parents=True, exist_ok=True)
            atomic_json(c.output / "failure.json", dict(status="failed", error=repr(exc)))
            continue

    from refiner_network_extension import run as check_remaining

    check_remaining(r, k, bk, physics, obj)


if __name__ == "__main__":
    import fcntl

    with (Q / "network/refinement.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run()
