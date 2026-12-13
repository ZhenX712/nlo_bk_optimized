"""Recompute step-41 through the public Tensor interface and compare the full VJP."""

import numpy as np
import torch
from physical_amplitude import H, atomic_json, base, pt
from refiner_archive import SOURCE, Q

from nlo_torch.spectral_refiner import RefinerConfig, SpectralRefiner, restoration_terms

if __name__ == "__main__":
    r, _, k, bk, c, obj, _ = base.setup(H)
    state = pt(SOURCE / "accepted.pt")
    n = state["N0"].cuda().requires_grad_()
    cfg = RefinerConfig(output=Q / "regression_interface", physics=c, bk=bk, updates=0)
    api = SpectralRefiner(r, k, cfg, plan=obj.plan)
    plan = pt(SOURCE / "mc100000_seed7/replay.pt").to("cuda")
    f, s = api.evaluate(n, replay=plan)
    loss, _ = restoration_terms(
        s,
        k,
        objective="positivity",
        floor=c["constraints"]["positive_floor"],
        margin=c["constraints"]["monotonicity_margin"],
    )
    grad = torch.autograd.grad(loss, n)[0]
    old = state["gradient_N0"].cuda()
    err = float((grad - old).norm() / old.norm())
    result = dict(
        N0_equal=torch.equal(n.cpu().detach(), state["N0"]),
        trajectory_equal=torch.equal(f.N.detach().cpu(), state["NrY"]),
        spectrum_equal=torch.equal(s.detach().cpu(), state["spectrum"]),
        gradient_equal=torch.equal(grad.cpu(), state["gradient_N0"]),
        gradient_relative_error=err,
        loss=float(loss.detach()),
        expected_loss=float(np.load(SOURCE / "gradients/joint.npz")["value"]),
    )
    assert (
        result["N0_equal"]
        and result["trajectory_equal"]
        and result["spectrum_equal"]
        and err < 1e-12
        and result["loss"] == result["expected_loss"]
    )
    np.savez_compressed(
        Q / "regression_interface/recomputed.npz",
        N0=n.detach().cpu(),
        NrY=f.N.detach().cpu(),
        spectrum=s.detach().cpu(),
        gradient=grad.cpu(),
    )
    atomic_json(Q / "regression_interface/verified.json", result)
    print(result, flush=True)
