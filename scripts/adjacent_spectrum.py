"""Local spectral diagnostics. Positive signed residuals violate the original margin.

No method in this file is a replacement for the two official quadratures.
"""

import math
import sys
from dataclasses import replace

import numpy as np
from scipy.special import j0


def denominator(k):
    scale = np.maximum(0.01 / (1 + (k / 2) ** 2) ** 2, 1e-9)
    return np.diff(np.log(k)) * np.maximum(0.5 * (scale[:-1] + scale[1:]), 1e-8)


def filon_adjacent(plan, amplitude, indices):
    """Difference the original moment rows *before* applying the same linear map.

    amplitude uses the same radial grid as plan (without the final BK node).
    """
    import torch

    from nlo_torch.numerics.momentum_differentiable import fourier_bessel_differentiable

    j = torch.as_tensor(indices, dtype=torch.long, device=plan.r.device).reshape(-1)
    if not j.numel() or bool(((j < 0) | (j >= len(plan.k) - 1)).any()):
        raise IndexError("expected left indices in the plan")
    # Keep the GEMV reduction shape fixed even if the caller batches several
    # rapidities. This is a sparse diagnostic, not the production batch path.
    if amplitude.ndim == 2:
        return torch.stack([filon_adjacent(plan, row, j) for row in amplitude])
    diff = replace(plan, k=plan.k[j], moments=plan.moments[j + 1] - plan.moments[j])
    return fourier_bessel_differentiable(plan.r, amplitude, diff.k, plan=diff)


def factors(module, r, states, kmax, order):
    """Observe the unmodified official FP64 quadrature. Keep full grid kmax."""
    out = {}

    def observe(frame, event, value):
        if event == "return" and frame.f_code == module.gauss_spectra.__code__:
            for key in ("radii", "measure", "edges", "weights", "interpolated", "active"):
                out[key] = frame.f_locals[key]

    old = sys.getprofile()
    try:
        sys.setprofile(observe)
        module.gauss_spectra(r, np.log(np.atleast_2d(states)), np.array([kmax]), order=order)
    finally:
        sys.setprofile(old)
    return out


def gauss_adjacent(f, k, j, which=0):
    """Direct kernel difference, pairwise, Kahan and high precision FP64-term sum."""
    import gmpy2 as mp

    x = f["radii"]
    u, v = j0(k[j : j + 2, None] * x)
    w = f["measure"][:, which]
    z = (v - u) * w
    s = c = 0.0
    for t in z.tolist():
        t -= c
        p = s + t
        c = (p - s) - t
        s = p
    with mp.context(precision=256):
        exact = mp.fsum(map(mp.mpfr, z.tolist()))
        absolute = mp.fsum(map(mp.mpfr, abs(z).tolist()))
        return dict(
            pairwise=float(z.sum()),
            compensated=s,
            fsum=math.fsum(z),
            term_sum_256=str(exact),
            abs_sum=float(absolute),
            cancellation=float(absolute / abs(exact)) if exact else None,
            subtract_products=math.fsum(v * w - u * w),
            subtract_sums=float(v @ w - u @ w),
        )


def verdict(delta, error, den):
    """Conservative empirical classification, never the formal acceptance decision."""
    if not np.isfinite([delta, error, den]).all() or den <= 0 or error < 0:
        raise ValueError("invalid difference or uncertainty")
    offset = delta + den * 1e-4
    if abs(offset) <= error:
        return "numerically unresolved"
    return "decreasing" if offset < 0 else "violation"
