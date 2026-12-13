"""Offline working-set and gamma response contrasts, never candidate directions."""

import time

import numpy as np
from numerical_analysis import DEST, write
from numerical_archive import SOURCE
from numerical_run import INDEPENDENT
from numerical_search import MAIN, extrema
from physical_amplitude import atomic_json, base, read, rel
from physical_attribution import rank
from scipy.interpolate import make_interp_spline


def compare(p):
    start = time.perf_counter()
    q = np.load(p / "qp.working_qp.npz")
    z = np.load(p / "candidate.npz")
    kk = read(p / "kkt.json")
    groups = read(p / "qp.json")["constraint_family_sizes"]
    label = np.array(list(groups))[
        np.searchsorted(np.cumsum(list(groups.values())), q["indices"], side="right")
    ]
    extra = np.char.startswith(label, "evolved_margin_") | np.char.startswith(
        label, "evolved_inward_"
    )
    families = {
        "all_present": np.zeros(len(label), bool),
        "gamma_prime": label == "gamma_nonincreasing",
        "all_initial_shape": (label == "Y0_strict_decrease") | extra,
        "only_inward": extra,
        "low_y_protection": np.char.startswith(label, "evolved_") & ~extra,
    }
    g = (z["gradient_logits"] * z["scale"])[z["mask"]]
    records = {}
    for key, omit in families.items():
        try:
            step, meta = base.project_qp(
                q["direction"], q["A"][~omit], q["b"][~omit], float(q["radius"])
            )
        except RuntimeError as err:
            records[key] = dict(error=str(err))
            continue
        violations = q["A"][omit] @ step - q["b"][omit]
        records[key] = dict(
            predicted=float(-step @ g),
            norm=meta["trust_norm"],
            violations=int(np.sum(violations > 0)),
        )
    np.testing.assert_allclose(
        records["all_present"]["predicted"], read(p / "proposal.json")["predicted"], rtol=1e-11
    )
    # Same log-quintic at every *new* local maximum. This separates movement of the peak
    # from the first-order response at that point.
    x = np.log(z["r"])
    after = z["N_after"]
    before = z["N_before"]
    xi, prime = extrema(z["r"], after)

    def d2(v):
        return 0.5 * make_interp_spline(x, v, k=5)(xi, 2)

    pre = d2(np.log(before))
    step = np.zeros_like(x)
    step[z["mask"]] = z["projected"]
    predicted = d2(z["jacobian"] * step / before)
    ulp = np.abs(np.spacing(np.log(before)))
    inward = 64 * (abs(0.5 * make_interp_spline(x, np.eye(len(x)), k=5)(xi, 2)) @ ulp)
    errors = prime - pre - predicted
    peaks = [
        dict(
            source=rel(p),
            r=float(np.exp(a)),
            prime_before=float(b),
            delta_linear=float(c),
            prime_after=float(d),
            error=float(e),
            slack=float(1.0e-12 - d),
            ulp_envelope=float(f),
        )
        for a, b, c, d, e, f in zip(xi, pre, predicted, prime, errors, inward, strict=True)
    ]
    return dict(
        diagnostic_only=True,
        source=rel(p),
        **rank(p, kk["rows"]),
        gamma_rows=kk["families"]["gamma_nonincreasing"],
        removed=records,
        seconds=time.perf_counter() - start,
    ), peaks


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    result = {}
    peaks = []
    for path in [SOURCE, INDEPENDENT, *sorted(MAIN.glob("step_*/try_*"))]:
        if not (path / "kkt.json").exists() or not (path / "proposal.json").exists():
            continue
        item, rows = compare(path)
        result[rel(path)] = item
        peaks.extend(rows)
        print(
            rel(path),
            item["rank"],
            {k: v.get("predicted") for k, v in item["removed"].items()},
            flush=True,
        )
    atomic_json(DEST / "working_set.json", result)
    write("gamma_linearization.csv", peaks)
