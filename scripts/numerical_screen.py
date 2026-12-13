"""Full-grid FP64 screen for all archived states, followed by local re-summation."""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from adjacent_spectrum import denominator, factors, gauss_adjacent
from numerical_inputs import ROOT, SITES, D, inputs, sources

sys.path.insert(0, str(ROOT / "results/experimental_gradient_optimization/formal_sources"))
import quadrature


def inspect_order(order, paths, output, sites):
    t = time.monotonic()
    r, k, states = inputs(paths)
    den = denominator(k)
    f = factors(quadrature, r, states, k[-1], order)
    w = f["measure"].T.copy()
    assert f["active"].all()
    assert np.array_equal(f["edges"], np.unique(np.r_[r[r < 850], np.linspace(0, 850, 8501)]))
    shape = len(states), len(k) - 1
    direct, absolute, batch, separate = (np.empty(shape) for _ in range(4))

    def block(i):
        end = min(i + 16, len(k) - 1)
        basis = quadrature.j0(k[i : end + 1, None] * f["radii"])
        batch[:, i:end] = np.diff(basis @ f["measure"], axis=0).T
        separate[:, i:end] = np.stack([np.diff(basis @ x) for x in w])
        for j, a in enumerate(np.diff(basis, axis=0)):
            for h, measure in enumerate(w):
                terms = a * measure
                direct[h, i + j] = terms.sum()
                absolute[h, i + j] = np.abs(terms).sum()

    with ThreadPoolExecutor(int(os.getenv("SCREEN_THREADS", "10"))) as ex:
        list(ex.map(block, range(0, len(k) - 1, 16)))
    details = {}
    saved = {}
    for h, (name, p) in enumerate(paths.items()):
        cases = {}
        for q in [p / "initial_gauss.npz", *sorted(p.glob("mc*/formal_spectra.npz"))]:
            if q.exists():
                cases[str(q.relative_to(p))] = np.diff(
                    np.load(q)[f"Gauss{order}"].reshape(-1, len(k))[0]
                )
        for key, val in cases.items():
            saved[name + "_" + key.replace("/", "_")] = val
        details[name] = {}
        for j in sites:
            row = gauss_adjacent(f, k, j, h)
            row["historical"] = {
                q: dict(delta=float(x[j]), residual=float(x[j] / den[j] + 1e-4))
                for q, x in cases.items()
            }
            for key, x in [("matrix", batch), ("single", separate)]:
                row[key] = float(x[h, j])
            row["residual"] = {
                s: float(float(row[s]) / den[j] + 1e-4)
                for s in (
                    "pairwise",
                    "compensated",
                    "term_sum_256",
                    "subtract_sums",
                    "matrix",
                    "single",
                )
            }
            details[name][j] = row
    np.savez_compressed(
        output / f"full_{order}.npz",
        k=k,
        den=den,
        states=states,
        names=list(paths),
        direct=direct,
        absolute=absolute,
        condition=absolute / abs(direct),
        matrix=batch,
        single=separate,
        signed=direct / den + 1e-4,
        **saved,
    )
    rec = dict(
        order=order, details=details, panels=len(f["edges"]) - 1, seconds=time.monotonic() - t
    )
    (output / f"screen_{order}.json").write_text(json.dumps(rec, indent=2, allow_nan=False) + "\n")
    print(order, rec["seconds"], flush=True)


if __name__ == "__main__":
    D.mkdir(exist_ok=True, parents=True)
    for order in (24, 40):
        inspect_order(order, sources(), D, SITES)
