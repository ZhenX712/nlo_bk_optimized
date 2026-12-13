"""Local full-MPFR Gauss study for the archived, root-free integration domain.

Use binary64 grid data exactly. Recompute logarithms, quintic collocation,
Legendre nodes and weights, taper, J0 and reduction at the requested precision.
No GPU, no BK solve, no invocation of the formal acceptance gate.
"""

import argparse
import json
import math
import multiprocessing as mproc
import sys
import time
from bisect import bisect_right

import gmpy2 as g
import numpy as np
from adjacent_spectrum import factors
from numerical_inputs import ROOT, SITES, D, inputs, sources

sys.path.insert(0, str(ROOT / "results/experimental_gradient_optimization/formal_sources"))
import quadrature

F = g.mpfr


def basis(x, t, d):
    i = min(bisect_right(t, x) - 1, len(t) - d - 2)
    b = [F(1)]
    for j in range(1, d + 1):
        carry = F(0)
        for h in range(j):
            left = t[i - j + h + 1]
            right = t[i + h + 1]
            v = b[h] / (right - left)
            b[h] = carry + (right - x) * v
            carry = (x - left) * v
        b.append(carry)
    return i - d, b


def quintic(r, n):
    """Banded collocation of the same degree-5 not-a-knot B-spline."""
    x = [g.log(a) for a in r]
    knots = [x[0]] * 6 + x[3:-3] + [x[-1]] * 6
    rows = []
    y = [g.log(a) for a in n]
    rhs = y.copy()
    for i, a in enumerate(x):
        first, b = basis(a, knots, 5)
        row = dict(enumerate(b, first))
        for j in range(first, i):
            if row[j]:
                v = row[j] / rows[j][j]
                for h, u in rows[j].items():
                    if h > j:
                        row[h] = row.get(h, 0) - v * u
                rhs[i] -= v * rhs[j]
        assert row[i] > 0
        rows.append(row)
    for i in reversed(range(len(x))):
        rhs[i] = (rhs[i] - sum(u * rhs[j] for j, u in rows[i].items() if j > i)) / rows[i][i]
    # Evaluate the spline and each derivative at the left of each knot span.
    # Divide by d! recursively to get coefficients for log-radius Horner evaluation.
    keys = knots[5:-6]
    poly = [[] for _ in keys]
    t = knots
    for d in range(5, -1, -1):
        for a, p in zip(keys, poly, strict=True):
            j, b = basis(a, t, d)
            p.append(sum(v * rhs[j + h] for h, v in enumerate(b)))
        if d:
            rhs = [
                d * (v - u) / ((6 - d) * (t[i + d + 1] - t[i + 1]))
                for i, (u, v) in enumerate(zip(rhs, rhs[1:]))
            ]
            t = t[1:-1]
    inner = [y[0], poly[0][1], F(0), F(0), F(0), F(0)]
    # Bernstein coefficient bound for every span including the truncated final one.
    # Fail closed if the implementation would need any interior clipping roots.
    upper = []
    for a, b, p in zip(keys, knots[6:-5], poly, strict=True):
        width = min(b, g.log(850)) - a
        if width <= 0:
            continue
        upper.extend(
            sum(p[h] * width**h * math.comb(i, h) / math.comb(5, h) for h in range(i + 1))
            for i in range(6)
        )
    if max(upper) >= 0 or inner[1] <= 0:
        raise ValueError("not certified root-free, split the clipping roots before integrating")
    return keys, [*poly, inner], max(upper)


def legendre(order):
    def value(x):
        a, b = F(1), x
        for j in range(2, order + 1):
            a, b = b, ((2 * j - 1) * x * b - (j - 1) * a) / j
        return b, order * (a - x * b) / (1 - x * x)

    out = []
    for j in range(order):
        z = -g.cos(g.const_pi() * (4 * j + 3) / (4 * order + 2))
        for _ in range(14):
            y, s = value(z)
            dz = y / s
            z -= dz
            if abs(dz) < g.exp2(4 - g.get_context().precision):
                break
        else:
            raise ArithmeticError("Legendre root did not converge")
        y, s = value(z)
        out.append((z, 2 / ((1 - z * z) * s * s)))
    return out


def taper(x):
    if x <= 600:
        return 1
    t = (x - 600) / 250
    return sum(math.comb(11, i) * t**i * (1 - t) ** (11 - i) for i in range(6))


def shape(z, p):
    a, b, c, d, e, f = p
    return g.expm1(a + z * (b + z * (c + z * (d + z * (e + z * f)))))


def panel_block(start):
    m = len(splines)
    acc = [[F(0)] * m for j in sites]
    # The paired contrasts below are for one representative state, step 36.
    contrast = [[F(0)] * 5 for j in sites]
    for panel in range(start, min(start + 64, len(edges) - 1)):
        a = edges[panel]
        half = (edges[panel + 1] - a) / 2
        for i, (node, w) in enumerate(nodes):
            x = a + half * (node + 1)
            log_radius = g.log(x)
            ix = bisect_right(keys, log_radius) - 1
            z = log_radius - keys[max(ix, 0)]
            fac = norm * x * w * half * taper(x)
            measures = [fac * shape(z, p[ix]) for p in splines]
            b = {j: g.j0(k[j] * x) for j in unique}
            for row, j in zip(acc, sites, strict=True):
                diff = b[j + 1] - b[j]
                for h, mass in enumerate(measures):
                    row[h] += diff * mass
            if compare:
                ix0 = panel * len(nodes) + i
                xd = float(fp["radii"][ix0])
                xf = F(xd)
                ld = g.log(xf)
                span = bisect_right(keys, ld) - 1
                zd = ld - keys[max(span, 0)]
                st = shape(zd, splines[reference][span])
                mass = F(float(fp["measure"][ix0, reference]))
                # Alternate one component at a time with shared abscissae.
                measure0 = norm * xf * F(float(wfp[ix0])) * taper(xf)
                sf = g.expm1(F(float(fp["interpolated"][reference, ix0])))
                b1 = {j: g.j0(F(float(k[j]) * xd)) for j in unique}
                b2 = {j: g.j0(k[j] * xf) for j in unique}
                for row, j in zip(contrast, sites, strict=True):
                    diff = b2[j + 1] - b2[j]
                    row[0] += (b1[j + 1] - b1[j]) * mass
                    row[1] += diff * mass
                    row[2] += diff * measure0 * sf
                    row[3] += diff * measure0 * st
                    row[4] += diff * norm * xf * w * half * taper(xf) * st
    return acc, contrast


def calculate(paths, out, order, bits, pairs, workers, diagnose=False):
    global keys, splines, edges, nodes, k, norm, fp, wfp, unique, sites, compare, reference
    target = out / f"mp_{order}_{bits}.json"
    if target.exists():
        old = json.loads(target.read_text())
        assert (
            old["indices"] == list(pairs)
            and old["sources"] == list(paths)
            and old["diagnose"] == diagnose
        )
        return
    start = time.perf_counter()
    g.get_context().precision = bits
    sites = pairs
    unique = sorted(set(pairs) | {j + 1 for j in pairs})
    r, kk, states = inputs(paths)
    k = list(map(F, kk.tolist()))
    rmp = list(map(F, r[:-1].tolist()))
    norms = []
    splines = []
    for state in states:
        keys, p, upper = quintic(rmp, list(map(F, state[:-1].tolist())))
        splines.append(p)
        norms.append(str(upper))
    panels = int(g.ceil(850 * k[-1] / 10))
    edges = sorted(
        set(
            [x for x in rmp if x < 850]
            + [F(850) * j / panels for j in range(panels + 1)]
            + [F(600)]
        )
    )
    norm = -2 * g.const_pi()
    nodes = legendre(order)
    compare = diagnose
    if compare:
        reference = list(paths).index("step_36")
        fp = factors(quadrature, r, states, kk[-1], order)
        assert fp["active"].all() and len(edges) == len(fp["edges"])
        wfp = (np.diff(fp["edges"])[:, None] / 2 * fp["weights"]).ravel()
    with mproc.get_context("fork").Pool(workers) as pool:
        parts = pool.map(panel_block, range(0, len(edges) - 1, 64), chunksize=1)

    # Deterministic reduction independent of worker count.
    def total(h, u, j):
        return g.fsum([a[h][u][j] for a in parts])

    data = {}
    for i, j in enumerate(pairs):

        def scale(x):
            return max(F(".01") / (1 + (x / 2) ** 2) ** 2, F("1e-9"))

        den = (g.log(k[j + 1]) - g.log(k[j])) * max((scale(k[j]) + scale(k[j + 1])) / 2, F("1e-8"))
        data[j] = dict(den=str(den), states={})
        for h, label in enumerate(paths):
            diff = total(0, i, h)
            data[j]["states"][label] = dict(delta=str(diff), residual=str(diff / den + F("1e-4")))
        if compare:
            data[j]["step36_contrasts"] = {
                key: str(total(1, i, h))
                for h, key in enumerate(
                    ("J0", "argument", "measure_arithmetic", "spline", "weights")
                )
            }
    record = dict(
        order=order,
        bits=bits,
        panels=len(edges) - 1,
        indices=list(pairs),
        sources=list(paths),
        diagnose=diagnose,
        logN_Bernstein_upper=norms,
        mpfr=g.mpfr_version(),
        gmpy2=g.version(),
        seconds=time.perf_counter() - start,
        workers=workers,
        data=data,
    )
    tmp = target.with_suffix(".pending")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(target)
    print(target, record["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()
    D.mkdir(exist_ok=True, parents=True)
    for order, bits in [(24, 80), (40, 128), (40, 80), (24, 128), (40, 256), (24, 256), (64, 256)]:
        calculate(sources(), D, order, bits, SITES, args.workers, diagnose=(bits == 128))
