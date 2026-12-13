"""Continue the actual latest accepted state with the existing flank safeguards."""

from physical_amplitude import ROOT, H, atomic_json, base, pt, read
from refiner_archive import Q

from nlo_torch.spectral_refiner import RefinerConfig, SpectralRefiner


def run():
    initial = Q / "positivity"
    ledger = sorted(initial.glob("branches/main/accepted/*.json"))
    if len(ledger) >= 3:
        return
    if not ledger:
        source = Q / "regression41/short"
    else:
        source = ROOT / read(ledger[-1])["source"]
    root = Q / "positivity_recovery"
    if (root / "result.json").exists():
        return
    r, _, k, bk, physics, obj, _ = base.setup(H)
    n = pt(source / "accepted.pt")["N0"].cuda()
    cfg = RefinerConfig(
        output=root, physics=physics, bk=bk, objective="positivity", updates=3 - len(ledger)
    )
    result = SpectralRefiner(r, k, cfg, plan=obj.plan).refine(n, resume=source)
    atomic_json(
        Q / "positivity_lineage.json",
        dict(
            continued_from=str(source),
            first=len(ledger),
            additional=sum(x["status"] == "accepted" for x in result.history),
            result=str(root / "result.json"),
        ),
    )
    from refiner_long import run as long_run

    long_run(root)


if __name__ == "__main__":
    run()
