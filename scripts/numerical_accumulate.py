"""Compensated and exact FP64-product sums on *all* adjacent intervals."""

import ctypes as ct
import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from adjacent_spectrum import factors
from numerical_inputs import ROOT, D, inputs, sources

sys.path.insert(0, str(ROOT / "results/experimental_gradient_optimization/formal_sources"))
import quadrature


def build(lib):
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-O3",
            "-fPIC",
            "-shared",
            str(Path(__file__).with_suffix(".cpp")),
            "-o",
            str(lib),
        ],
        check=True,
    )
    fun = ct.CDLL(str(lib)).accumulate
    vec = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    fun.argtypes = [
        ct.c_int,
        vec,
        vec,
        vec,
        np.ctypeslib.ndpointer(dtype=np.uint32, ndim=1, flags="C_CONTIGUOUS"),
    ]
    fun.restype = ct.c_int
    return fun


def full(order, fun):
    t = time.perf_counter()
    r, k, n = inputs()
    fp = factors(quadrature, r, n, k[-1], order)
    measure = fp["measure"].T.copy()
    counts = len(n), len(k) - 1
    limbs = np.empty((*counts, 68), dtype=np.uint32)
    kahan = np.empty(counts)
    exact = np.empty(counts)

    def task(start):
        end = min(start + 12, len(k) - 1)
        basis = quadrature.j0(k[start : end + 1, None] * fp["radii"])
        for j, diff in enumerate(np.diff(basis, axis=0), start):
            for h, w in enumerate(measure):
                x = limbs[h, j]
                if fun(len(w), diff, w, kahan[h, j : j + 1], x):
                    raise ArithmeticError("nonfinite sum")
                exact[h, j] = int.from_bytes(x.astype("<u4").tobytes(), "little", signed=True) / (
                    1 << 1074
                )

    with ThreadPoolExecutor(10) as pool:
        list(pool.map(task, range(0, len(k) - 1, 12)))
    for root in [D, D / "extended"]:
        saved = json.loads((root / f"screen_{order}.json").read_text())["details"]
        for h, key in enumerate(sources()):
            for j, row in saved[key].items():
                assert exact[h, int(j)] == row["fsum"] == float(row["term_sum_256"])
                assert kahan[h, int(j)] == row["compensated"]
    grid = np.load(D / f"full_{order}.npz")
    np.savez_compressed(
        D / f"exact_{order}.npz",
        names=list(sources()),
        k=k,
        limbs=limbs,
        exact=exact,
        kahan=kahan,
        exact_signed=exact / grid["den"] + 1e-4,
        kahan_signed=kahan / grid["den"] + 1e-4,
        exact_condition=grid["absolute"] / abs(exact),
    )
    print(
        order,
        time.perf_counter() - t,
        "max pairwise error",
        abs(grid["direct"] - exact).max(),
        "max compensated error",
        abs(kahan - exact).max(),
        flush=True,
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        func = build(Path(tmp) / "accumulate.so")
        for order in (24, 40):
            full(order, func)
