"""Read-only conditioning study of the high-k adjacent interval. Never modifies the formal gate."""

import sys
import time

import numpy as np
from physical_amplitude import CONFIGS, ROOT, P, atomic_json, base, log, read, rel, saved


def probe(module, r, n, k, order):
    # Observe the formal integrator's final FP64 factors without changing any
    # quadrature result or copying its spline/weights/panel implementation.
    factors = {}

    def record(frame, event, value):
        if event == "return" and frame.f_code == module.gauss_spectra.__code__:
            for key in ("radii", "measure"):
                factors[key] = frame.f_locals[key]

    old = sys.getprofile()
    try:
        sys.setprofile(record)
        result = module.gauss_spectra(r, np.log(n)[None, :], k, order=order)[0, :2]
    finally:
        sys.setprofile(old)
    kernel = module.j0(k[:2, None] * factors["radii"])
    contributions = kernel * factors["measure"][:, 0]
    delta = np.diff(contributions, axis=0)[0]
    return dict(
        order=order,
        adjacent_difference=float(result[1] - result[0]),
        pairwise_term_difference_sum=float(delta.sum()),
        sum_abs_adjacent_terms=float(abs(delta).sum()),
        spectrum=result.tolist(),
        sum_abs_spectral_terms=abs(contributions).sum(axis=1).tolist(),
        panels_times_nodes=len(delta),
    )


if __name__ == "__main__":
    start = time.perf_counter()
    root = P / "branches/selected/step_36"
    src = ROOT / read(root / "try_00/design.json")["parent"]
    k = np.load(saved(src, *CONFIGS[0]) / "formal_spectra.npz")["k"]
    module = base.formal_module("quadrature")
    scale = np.maximum(0.01 / (1 + (k / 2) ** 2) ** 2, 1.0e-9)
    den = np.diff(np.log(k)) * np.maximum(0.5 * (scale[:-1] + scale[1:]), 1e-8)
    j = 7595
    result = {}
    for file in sorted(root.glob("try_*/initial_gauss.npz")):
        p = file.parent
        z = np.load(p / "candidate.npz")
        a = np.load(file)
        row = result[p.name] = dict(source=rel(p), saved_residuals={})
        for method in ("Gauss24", "Gauss40"):
            signed = np.diff(a[method].reshape(-1)) / den + 1e-4
            row["saved_residuals"][method] = dict(
                at_site=float(signed[j]), failed_indices=np.where(signed > 0)[0].tolist()
            )
        if p.name in ("try_01", "try_07"):
            orders = [
                probe(module, z["r"], z["N_after"], k[[j, j + 1, -1]], t)
                for t in (16, 24, 32, 40, 48, 64, 80, 96)
            ]
            for x in orders:
                x["probe_residual"] = x["adjacent_difference"] / float(den[j]) + 1.0e-4
            row["separate_order_probes"] = orders
    out = dict(
        diagnostic_only=True,
        k=k[j : j + 2].tolist(),
        index=j,
        denominator=float(den[j]),
        trials=result,
        seconds=time.perf_counter() - start,
    )
    atomic_json(P / "diagnostics/gauss_high_k.json", out)
    log("gauss_sensitivity", seconds=out["seconds"])
