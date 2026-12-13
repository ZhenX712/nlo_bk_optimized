"""Assemble paired contrasts and precision curves without collapsing official results."""

import csv
import json
from decimal import Decimal as F
from decimal import localcontext

import numpy as np
from adjacent_spectrum import verdict
from numerical_inputs import ROOT, D, inputs, sources
from numerical_local import classify


def read(p):
    return json.loads(p.read_text())


def save(p, rows):
    with p.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def collect():
    _, k, _ = inputs()
    grids = {o: np.load(D / f"full_{o}.npz") for o in [24, 40]}
    den = grids[24]["den"]
    cases = []
    contrasts = []
    convergence = []
    for root in [D, D / "extended"]:
        runs = [read(p) for p in sorted(root.glob("mp_*.json"))]
        ref = runs[-1]
        assert (ref["order"], ref["bits"]) == (64, 256)
        screens = {o: read(root / f"screen_{o}.json")["details"] for o in grids}
        for j in ref["indices"]:
            idx = str(j)
            data = ref["data"][idx]
            for h, (name, folder) in enumerate(sources().items()):
                deltas = [x["data"][idx]["states"][name]["delta"] for x in runs]
                assert ref["sources"][h] == name
                v = classify(deltas, data["den"])
                for run, diff in zip(runs, deltas, strict=True):
                    sub = run["data"][idx]["states"][name]
                    convergence.append(
                        dict(
                            source=name,
                            j=j,
                            k=k[j],
                            k_next=k[j + 1],
                            order=run["order"],
                            bits=run["bits"],
                            **sub,
                            error_vs_64_256=str(abs(F(diff) - F(v["delta"]))),
                        )
                    )
                for order, grid in grids.items():
                    fp = screens[order][name][idx]
                    official = folder / "initial_gauss.npz"
                    complete = folder / "mc100000_seed7/formal_spectra.npz"

                    def historical(p):
                        if p.exists():
                            return np.diff(np.load(p)[f"Gauss{order}"].reshape(-1, len(k))[0])[j]

                    early = historical(official)
                    full = historical(complete)
                    err = abs(F(fp["term_sum_256"]) - F(v["delta"]))
                    term = float(fp["term_sum_256"])
                    cases.append(
                        dict(
                            source=name,
                            folder=str(folder.relative_to(ROOT)),
                            order=order,
                            j=j,
                            k=k[j],
                            k_next=k[j + 1],
                            denominator=den[j],
                            official=early,
                            official_trajectory=full,
                            official_signed=None if early is None else early / den[j] + 1e-4,
                            trajectory_signed=None if full is None else full / den[j] + 1e-4,
                            batch_delta=None if full is None or early is None else full - early,
                            single=grid["single"][h, j],
                            matrix=grid["matrix"][h, j],
                            subtract_products=fp["subtract_products"],
                            direct_pairwise=fp["pairwise"],
                            kahan=fp["compensated"],
                            fp_terms_256=fp["term_sum_256"],
                            condition=fp["cancellation"],
                            abs_sum=fp["abs_sum"],
                            mp_condition=fp["abs_sum"] / abs(float(v["delta"])),
                            fp_term_error=str(err),
                            term_residual=term / den[j] + 1e-4,
                            fp_vs_reference=verdict(term, float(err), den[j]),
                            **v,
                        )
                    )
                    if name == "step_36":
                        run = next(a for a in runs if a["order"] == order and a["bits"] == 128)
                        detail = run["data"][idx]
                        stages = {
                            "archived": str(early),
                            "direct_pairwise": str(fp["pairwise"]),
                            "term_sum_256": fp["term_sum_256"],
                            **detail["step36_contrasts"],
                            "full_mp": detail["states"][name]["delta"],
                            "order64_256": v["delta"],
                        }
                        last = None
                        for key, value in stages.items():
                            contrasts.append(
                                dict(
                                    order=order,
                                    j=j,
                                    stage=key,
                                    delta=value,
                                    change=None if last is None else str(F(value) - last),
                                    residual=str(F(value) / F(data["den"]) + F(".0001")),
                                )
                            )
                            last = F(value)
    save(D / "pairs.csv", cases)
    save(D / "contrasts.csv", contrasts)
    save(D / "convergence.csv", convergence)
    indices = sorted(set(x["j"] for x in cases))
    risk = np.maximum(grids[24]["signed"], grids[40]["signed"]) >= -np.maximum(
        1e-5, 2 * abs(grids[24]["signed"] - grids[40]["signed"])
    )
    assert not set(np.where(risk)[1]) - set(indices)
    result = dict(
        indices=indices,
        states=len(sources()),
        all_grid_screen=np.flatnonzero(risk.any(0)).tolist(),
        statuses={
            x: sum(row["status"] == x for row in cases) // 2
            for x in ("decreasing", "violation", "numerically unresolved")
        },
        changes=[
            dict(
                name=row["source"],
                order=row["order"],
                j=row["j"],
                formal=row["official_signed"],
                mp=row["signed"],
            )
            for row in cases
            if row["official_signed"] is not None
            and (row["official_signed"] > 0) != (float(row["signed"]) > 0)
        ],
        max_difference={
            f"{o}_{p}": str(
                max(
                    F(x["error_vs_64_256"])
                    for x in convergence
                    if x["order"] == o and x["bits"] == p
                )
            )
            for o, p in sorted(set((x["order"], x["bits"]) for x in convergence))
        },
    )
    (D / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    with localcontext() as c:
        c.prec = 95
        collect()
