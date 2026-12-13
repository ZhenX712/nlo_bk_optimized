"""Read-only unified accounting of API experiments and strict gradient gates."""

import csv

import numpy as np
from physical_amplitude import ROOT, atomic_json, read
from refiner_archive import Q


def write(path, rows):
    if not rows:
        return
    with path.open("w") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def analyze():
    dest = Q / "analysis"
    dest.mkdir(exist_ok=True)
    trials = []
    spectra = []
    gradients = []
    for f in sorted(Q.glob("**/proposal.json")):
        if any(p.startswith("protocol_invalid_") for p in f.parts):
            continue
        if any(x in f.parts for x in ["regression41", "start", "network_selection_v1"]):
            continue
        p = read(f)
        folder = f.parent
        record = dict(
            source=str(folder.relative_to(ROOT)),
            passed_initial=p.get("passed"),
            error=p.get("error"),
            radius=p.get("radius"),
            predicted=p.get("predicted"),
            seconds=p.get("qp_s", p.get("seconds")),
        )
        for tag in ["acceptance", "rejection", "provisional"]:
            q = folder / (tag + ".json")
            if q.exists():
                record.update({k: v for k, v in read(q).items() if k not in ("loss", "counts")})
        if (folder / "validation.json").exists():
            v = read(folder / "validation.json")
            record["dynamic_status"] = v["status"]
            for key, row in v["checks"].items():
                record[key + "_actual"] = row["actual"]
                record[key + "_passed"] = row["passed"]
                record[key + "_reason"] = " | ".join(
                    s for m in row["methods"].values() for s in m["reasons"]
                )
        if (folder / "hera.json").exists():
            record.update({"hera_" + k: v for k, v in read(folder / "hera.json").items()})
        if (folder / "kkt.json").exists():
            record.update(
                {
                    k: v
                    for k, v in read(folder / "kkt.json").items()
                    if k in ("stationarity", "primal", "dual", "complementarity", "active")
                }
            )
        trials.append(record)
    for f in sorted(Q.glob("**/audit.json")):
        if any(p.startswith("protocol_invalid_") for p in f.parts):
            continue
        if any(x in f.parts for x in ["regression41", "network_selection_v1"]):
            continue
        d = read(f)
        for method, item in d.items():
            rows = item.get("by_y", item.get("rows", [])) if isinstance(item, dict) else []
            for r in rows:
                flat = dict(
                    source=str(f.parent.relative_to(ROOT)),
                    method=method,
                    **{k: v for k, v in r.items() if not isinstance(v, (list, dict))},
                )
                spectra.append(flat)
    for f in sorted(Q.glob("**/gradients/*.npz")):
        if any(p.startswith("protocol_invalid_") for p in f.parts):
            continue
        if "regression41" in f.parts:
            continue
        a = np.load(f)
        if "N0" in a:
            gradients.append(
                dict(
                    path=str(f.relative_to(ROOT)),
                    value=float(a["value"]),
                    norm=float(np.linalg.norm(a["N0"])),
                    seconds=float(a["seconds"]) if "seconds" in a else None,
                    finite=bool(np.isfinite(a["N0"]).all()),
                )
            )
    gates = {}
    for mc in (100000, 500000):
        for y in (2, 4, 10):
            p = Q / f"gradient_acceptance/{mc}/results/large_571_y{y}_mc{mc}.json"
            if not p.exists():
                continue
            g = read(p)
            completed = (p.parents[1] / "completed.json").exists()
            directions = g["directions"] if completed or g["status"] == "validating" else []
            gates[f"{mc}_{y}"] = dict(
                status=g["status"] if completed or directions else "running canonical recheck",
                directions=len(directions),
                failures=[
                    dict(name=x["name"], analytic=x["analytic"], estimates=x["estimates"])
                    for x in directions
                    if not all(e["passed"] for e in x["estimates"])
                ],
                tolerance=dict(atol=2e-6, rtol=5e-4),
                sampling_and_steps_frozen=True,
                UV_dynamic=True,
                active_loss_switches="none, historical objective is linear in trajectory",
            )
    write(dest / "trials.csv", trials)
    write(dest / "spectra.csv", spectra)
    write(dest / "gradients.csv", gradients)
    atomic_json(dest / "gradient_gates.json", gates)
    accepted_rows = []
    for root in (
        Q / "positivity",
        Q / "positivity_recovery",
        Q / "strict",
        Q / "smooth_refinement",
    ):
        for ticket in sorted(root.glob("branches/main/accepted/*.json")):
            entry = read(ticket)
            for mc, seed in ((100000, 7), (100000, 59), (500000, 7), (500000, 59)):
                before, after = [
                    read(ROOT / entry[key] / f"mc{mc}_seed{seed}/audit.json")
                    for key in ("parent", "source")
                ]
                for method in ("Filon", "Gauss24", "Gauss40"):
                    a, b = before[method], after[method]
                    for ya, yb in zip(a["by_y"], b["by_y"]):
                        row = dict(
                            branch=root.name,
                            update=entry["index"],
                            source=entry["source"],
                            MC=mc,
                            seed=seed,
                            method=method,
                            y=ya["y"],
                            rho=entry["rho"],
                            radius=entry["radius"],
                        )
                        for name in (
                            "minimum",
                            "negative_points",
                            "below_floor",
                            "maximum",
                            "integral_logk",
                            "positivity",
                            "shape",
                            "slope_max",
                            "rising_intervals",
                            "flat",
                            "strict_decrease_violations",
                        ):
                            row[name + "_before"], row[name + "_after"] = ya[name], yb[name]
                        accepted_rows.append(row)
    write(dest / "accepted_metrics.csv", accepted_rows)
    atomic_json(
        dest / "status.json",
        dict(
            trials=len(trials),
            accepted=sum(r.get("status") == "accepted" for r in trials),
            rejected=sum(r.get("status") == "rejected" for r in trials),
            provisional=sum(r.get("dynamic_status") == "provisional" for r in trials),
            gates=gates,
            regression=read(Q / "regression_interface/verified.json")
            if (Q / "regression_interface/verified.json").exists()
            else None,
        ),
    )
    print("ANALYSIS", len(trials), len(spectra), len(gradients), flush=True)


if __name__ == "__main__":
    analyze()
