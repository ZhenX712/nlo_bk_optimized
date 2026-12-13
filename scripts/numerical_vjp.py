"""CPU regression with the actual 571-point checkpoint and archived tapered moments."""

from dataclasses import replace

import numpy as np
import torch
from adjacent_spectrum import filon_adjacent
from numerical_inputs import ROOT, D, inputs
from physical_amplitude import atomic_json, read

from nlo_torch.numerics.momentum_differentiable import fourier_bessel_differentiable


def run():
    torch.set_num_threads(2)
    plan = torch.load(
        ROOT / "results/experimental_gradient_optimization/filon_plan.pt",
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    sites = read(D / "summary.json")["indices"]
    r, k, states = inputs()
    np.testing.assert_array_equal(plan.r, r[:-1])
    np.testing.assert_array_equal(plan.k, k)
    indices = np.stack((sites, np.array(sites) + 1), axis=1).ravel()
    sub = replace(plan, k=plan.k[indices], moments=plan.moments[indices])
    n = torch.from_numpy(states[3]).requires_grad_()
    left = torch.arange(0, len(indices), 2)
    a = filon_adjacent(sub, n[:-1], left)
    b = fourier_bessel_differentiable(sub.r, n[:-1], sub.k, plan=sub).diff()[left]
    batched = filon_adjacent(sub, torch.from_numpy(states[:, :-1]), left)[3]
    details = []
    for h, j in enumerate(sites):

        def vjp(x):
            return torch.autograd.grad(x[h], n, retain_graph=True)[0]

        direct, standard = vjp(a), vjp(b)
        error = (direct - standard).norm() / standard.norm()
        assert error < 1e-9 and torch.isfinite(direct).all()
        details.append(
            dict(
                j=j,
                k=float(k[j]),
                relative_vjp=float(error),
                direct=float(a[h].detach()),
                standard=float(b[h].detach()),
                batch_difference=float((a[h].detach() - batched[h]).abs()),
            )
        )
    atomic_json(D / "vjp.json", details)
    for key in ["relative_vjp", "batch_difference"]:
        print(key, max(x[key] for x in details))


if __name__ == "__main__":
    run()
