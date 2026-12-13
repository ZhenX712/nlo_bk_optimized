"""Actual fresh adaptive step-41 regression, including its full initial VJP."""

import time

import numpy as np
import torch
from physical_amplitude import H, atomic_json, base, pt
from refiner_archive import SOURCE, Q

from nlo_torch.spectral_refiner import RefinerConfig, SpectralRefiner
from nlo_torch.spectral_refiner.objectives import restoration_terms


def run():
    out = Q / "regression_fresh"
    if (out / "verified.json").exists():
        return
    r, _, k, bk, physics, obj, _ = base.setup(H)
    old = pt(SOURCE / "accepted.pt")
    n = old["N0"].cuda().requires_grad_()
    reference = pt(SOURCE / "mc100000_seed7/state.pt")
    plan = pt(SOURCE / "mc100000_seed7/replay.pt")
    cfg = RefinerConfig(out, physics, plan.config, maxy=3.0, objective="positivity", updates=0)
    t = time.monotonic()
    flow, s = SpectralRefiner(r, k, cfg, plan=obj.plan).evaluate(n)
    torch.cuda.synchronize()
    forward = time.monotonic() - t
    assert flow.replay.method == "adaptive"
    delta = float((flow.N.detach().cpu() - reference["NrY"]).abs().max())
    ds = float((s.detach().cpu() - reference["spectrum"]).abs().max())
    assert delta < 1e-12 and ds < 1e-12
    j = restoration_terms(s, k, objective="positivity")[0]
    t = time.monotonic()
    (g,) = torch.autograd.grad(j, n)
    torch.cuda.synchronize()
    backward = time.monotonic() - t
    target = old["gradient_N0"].cuda()
    relative = float((g - target).norm() / target.norm())
    assert relative < 1e-10
    np.savez_compressed(
        out / "state.npz",
        r=r.cpu(),
        k=k.cpu(),
        N0=n.detach().cpu(),
        y=flow.y.cpu(),
        N=flow.N.detach().cpu(),
        spectrum=s.detach().cpu(),
        gradient=g.cpu(),
    )
    torch.save(flow.replay.to("cpu"), out / "replay.pt")
    atomic_json(
        out / "verified.json",
        dict(
            method=flow.replay.method,
            trajectory_max_abs=delta,
            spectrum_max_abs=ds,
            gradient_relative_error=relative,
            loss=float(j.detach()),
            forward_s=forward,
            backward_s=backward,
            accepted_steps=len(flow.replay.steps),
        ),
    )
    print("FRESH_REGRESSION", relative, delta, flush=True)


if __name__ == "__main__":
    run()
