"""Independent step-41 shape branch with a fresh Ymax=3.4 adjoint."""

from physical_amplitude import H, base, pt
from refiner_archive import SOURCE, Q

from nlo_torch.spectral_refiner import RefinerConfig, SpectralRefiner

if __name__ == "__main__":
    from refiner_positivity_recovery import run as recover

    recover()
    r, _, k, bk, c, obj, _ = base.setup(H)
    n = pt(SOURCE / "accepted.pt")["N0"].cuda()
    cfg = RefinerConfig(
        output=Q / "strict",
        physics=c,
        bk=bk,
        maxy=3.4,
        objective="strict",
        updates=3,
        attempts=5,
        protect_through=1.4,
    )
    res = SpectralRefiner(r, k, cfg, plan=obj.plan).refine(n)
    print("FINAL", res.status, flush=True)
