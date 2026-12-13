"""Estimate search reserves from old quadratures, true Filon and nonlinear response."""

import numpy as np
import torch
from adjacent_spectrum import denominator, filon_adjacent
from numerical_inputs import BR, SITES, D, inputs, sources
from numerical_run import Run
from physical_amplitude import ROOT, atomic_json, read


def calibration():
    run = Run()
    r, k, states = inputs()
    gauss = [np.load(D / f"full_{o}.npz") for o in (24, 40)]
    shapes = []
    filon = []
    slopes = []
    shifts = []
    radii = []
    t = torch.as_tensor(SITES, device="cuda")
    den = denominator(k)
    for i, (name, path) in enumerate(sources().items()):
        record = path if (path / "candidate.npz").exists() else BR / "step_34/try_00"
        spec = read(record / "design.json")
        old = np.load(ROOT / spec["parent"] / "candidate.npz")
        candidate = np.load(path / ("candidate.npz" if record == path else "replay.npz"))
        z0 = torch.from_numpy(old["logits"]).cuda()
        z = torch.from_numpy(candidate["logits"]).cuda()

        def obj(v):
            n = torch.func.functional_call(run.model, {"logits": v})
            return run.c.families(n)["Y0_strict_decrease"]

        before, linear = torch.autograd.functional.jvp(obj, z0, z - z0)
        after = obj(z)
        n = torch.func.functional_call(run.model, {"logits": z})
        assert np.array_equal(n.cpu(), states[i])
        direct = filon_adjacent(run.obj.plan, n[:-1], t)
        filon.append((direct / torch.from_numpy(den[list(SITES)]).cuda() + 1e-4).cpu().numpy())
        radii.append(spec["radius"])
        slopes.append(after.cpu().numpy())
        shifts.append((after - before - linear).cpu().numpy())
        variants = []
        for a in gauss:
            variants.extend([a[x][i] / den + 1e-4 for x in ["single", "matrix", "direct"]])
            variants.extend([a[x] / den + 1e-4 for x in a.files if x.startswith(name + "_")])
        shapes.append(variants)
    # Include order, summation and batch spread plus Filon bias. Explicitly
    # include the full-MPFR answer where available.
    ref = read(D / "mp_64_256.json")["data"]
    errors = np.stack([np.max(np.abs(a - s), axis=0) for a, s in zip(shapes, slopes, strict=True)])
    for h, name in enumerate(sources()):
        for j in SITES:
            errors[h, j] = max(
                errors[h, j], abs(slopes[h][j] - float(ref[str(j)]["states"][name]["residual"]))
            )
    rounding = errors.max(0)
    radii = np.array(radii)
    shifts = np.array(shifts)
    # Avoid dividing tiny-step roundoff by R^2. Calibrate curvature only at
    # historically useful radii (steps 33 and 34, including independent 399).
    useful = radii >= read(BR / "step_33/try_00/design.json")["radius"]
    quadratic = np.max(abs(shifts[useful]) / radii[useful, None] ** 2, axis=0)
    np.savez_compressed(
        D / "calibration.npz",
        k=k,
        den=den,
        names=list(sources()),
        radii=radii,
        slopes=slopes,
        direct_filon=filon,
        errors=errors,
        shifts=shifts,
        rounding=rounding,
        quadratic=quadratic,
    )
    before = slopes[list(sources()).index("step_36")]
    risk = {}
    for R in [radii.max() / 4, radii.max() / 2, radii.max(), radii.max() * 2]:
        reserve = 2 * (rounding + quadratic * R**2)
        js = np.union1d(np.flatnonzero(before > -2 * reserve), SITES)
        risk[str(R)] = [
            dict(
                j=int(j),
                k=float(k[j]),
                before=float(before[j]),
                spread=float(rounding[j]),
                nonlinear=float(quadratic[j] * R**2),
                reserve=float(reserve[j]),
            )
            for j in js
        ]
        print(
            R,
            len(js),
            [(int(j), round(float(before[j]), 8), round(float(reserve[j]), 8)) for j in js[:24]],
        )
    atomic_json(D / "calibration.json", risk)


if __name__ == "__main__":
    calibration()
