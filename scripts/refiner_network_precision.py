"""CPU Y0 audits and high-precision clipping checks on the selected real outputs."""

from types import SimpleNamespace

import numpy as np
import torch
from numerical_mp import calculate
from physical_amplitude import H, atomic_json, base, digest, pt, read
from refiner_archive import Q

from nlo_torch.spectral_refiner.backend import objective

if __name__ == "__main__":
    torch.set_num_threads(2)
    original = pt(H / "physical_input.pt")
    physics = read(H / "input_provenance.json")["formal_config"]
    plan = torch.load(
        base.PREVIOUS / "filon_plan.pt", map_location="cpu", weights_only=False, mmap=True
    )
    for i in (1, 2, 3):
        folder = Q / f"network/network_{i}"
        a = np.load(folder / "input.npz")
        r, k, n = [torch.from_numpy(a[x]) for x in ("r", "k", "N0")]
        obj = objective(
            SimpleNamespace(
                r=r, k=k, plan=plan, config=SimpleNamespace(output=folder, physics=physics)
            )
        )
        c = base.InitialConstraints(r, n, obj)
        groups = c.families(n)
        # The v1 residuals are already archived. Keep a labeled copy before correcting selection.
        old = folder / "residuals.npz"
        if old.exists() and not (folder / "residuals_selection_v1.npz").exists():
            old.rename(folder / "residuals_selection_v1.npz")
        np.savez_compressed(old, **{name: value.detach().numpy() for name, value in groups.items()})
        atomic_json(
            folder / "cpu_initial_audit.json",
            dict(audit=c.audit(n), input_sha256=digest(folder / "input.npz"), device="CPU"),
        )
        probe = folder / "precision_input"
        probe.mkdir(exist_ok=True)
        np.savez_compressed(probe / "candidate.npz", r=r, N_after=n)
        j = int(groups["Y0_strict_decrease"].argmax())
        pairs = sorted(set([j, 7595, 7842]))
        out = probe / "reference"
        out.mkdir(exist_ok=True)
        for order, bits in [(24, 80), (40, 128), (40, 256)]:
            calculate({f"network_{i}": probe}, out, order, bits, pairs, 12)
        print("NETWORK_PRECISION", i, j, flush=True)
