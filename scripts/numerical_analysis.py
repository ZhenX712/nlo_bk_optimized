"""Summarize all trials, even those without a dynamic pass, and audit active rows."""

import csv
import json

import numpy as np
from adjacent_spectrum import denominator
from numerical_archive import SOURCE, Q
from numerical_run import INDEPENDENT
from numerical_search import MAIN, extrema
from physical_amplitude import CONFIGS, METHODS, ROOT, atomic_json, read, rel, saved, spectrum
from physical_attribution import rank
from verify_numerical_margin import chain

DEST = Q / "analysis"


def write(name, rows):
    if not rows:
        return
    with (DEST / name).open("w") as f:
        writer = csv.DictWriter(
            f, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def proposals():
    data = []
    for p in sorted(MAIN.glob("step_*/try_*")):
        if not (p / "design.json").is_file():
            continue
        spec = read(p / "design.json")
        row = dict(
            source=rel(p), radius=spec["radius"], parent=spec["parent"], status="provisional"
        )
        for tag in ("acceptance", "rejection", "interrupted"):
            if (p / (tag + ".json")).exists():
                rec = read(p / (tag + ".json"))
                row.update(status=rec.get("status", tag), reason=rec.get("reason"))
        if (p / "validation.json").exists():
            v = read(p / "validation.json")
            row["configs"] = len(v["checks"])
            if "100000_7" in v["checks"]:
                c = v["checks"]["100000_7"]
                row.update(
                    actual=c["actual"], rho=c["rho"], count=c["methods"]["Filon"]["counts"][1]
                )
        if (p / "proposal.json").exists():
            prop = read(p / "proposal.json")
            row.update(
                prediction=prop.get("predicted"),
                qp_s=prop.get("qp_s", prop.get("seconds")),
                audit_s=prop.get("audit_s"),
                initial_gauss_s=prop.get("formal_initial", {}).get("seconds"),
            )
            if "kkt" in prop:
                kk = read(p / "kkt.json")
                row.update(rank(p, kk["rows"]))
                row.update(
                    gamma_rows=kk["families"]["gamma_nonincreasing"],
                    **{k: kk[k] for k in ["stationarity", "primal", "dual", "complementarity"]},
                )
                row.update(prop["extrema"])
                trust = read(p / "trust.json")
                row.update(
                    {key: trust[key] for key in ("delta_N_L2", "relative_Linf", "actual_occupancy")}
                )
                marg = read(p / "margins.json")
                for key, v in marg["nearest"].items():
                    row[key + "_slack"] = v["slack"]
                    row[key + "_index"] = v["index"]
                for j in ("5713", "7595"):
                    for key in ("Filon", "Gauss24", "Gauss40"):
                        row[key + "_" + j] = marg["rows"][j]["after"].get(key)
                if (p / "precision/verdict.json").exists():
                    row["reviewed_pairs"] = len(read(p / "precision/verdict.json"))
                    row["mp_worst"] = max(
                        float(z["signed"]) for z in read(p / "precision/verdict.json").values()
                    )
        timing = [read(f)["timing"] for f in p.glob("mc*/audit.json")]
        for key in ["forward_s", "formal_audit_s"]:
            row[key] = sum(x[key] for x in timing)
        data.append(row)
    write("proposals.csv", data)
    return data


def actual():
    states = {
        "36": SOURCE,
        "399": INDEPENDENT,
        **{str(x["index"]): ROOT / x["source"] for x in chain()},
    }
    totals = []
    slices = []
    margins = []
    peaks = []
    for label, p in states.items():
        z = np.load(p / "candidate.npz")
        xi, gp = extrema(z["r"], z["N_after"])
        for j, x in enumerate(xi):
            peaks.append(
                dict(step=label, r=np.exp(x), log_r=x, gamma_prime=gp[j], slack=1e-12 - gp[j])
            )
        k = np.load(saved(p, *CONFIGS[0]) / "formal_spectra.npz")["k"]
        den = denominator(k)
        for mc, seed in CONFIGS:
            data = read(saved(p, mc, seed) / "audit.json")
            for method in METHODS:
                rec = data[method]
                rows = rec["by_y"]
                keys = (
                    "joint",
                    "negative_points",
                    "below_floor",
                    "maximum",
                    "integral_logk",
                    "focused",
                    "all_positive",
                    "all_strict",
                )
                common = dict(step=label, mc=mc, seed=seed, method=method)
                totals.append(
                    dict(
                        **common,
                        **{k: rec[k] for k in keys},
                        minimum=rec["worst"]["minimum"],
                        strict=sum(a["strict_decrease_violations"] for a in rows),
                        rising=sum(a["rising_intervals"] for a in rows),
                        formal_window_observed=not (
                            rows[0]["strict_decrease_violations"]
                            or rows[0]["formal_fail"]
                            or rows[10]["formal_fail"]
                        ),
                    )
                )
                for row in rows:
                    slices.append(
                        dict(**common, **{k: v for k, v in row.items() if k != "intervals"})
                    )
                sl = np.diff(spectrum(p, mc, seed, method)[0]) / den + 1e-4
                margins.append(
                    dict(
                        **common,
                        j=sl.argmax(),
                        k=k[sl.argmax()],
                        slack=-sl.max(),
                        slack_5713=-sl[5713],
                        slack_7595=-sl[7595],
                        slack_7842=-sl[7842],
                    )
                )
    write("states.csv", totals)
    write("short_slices.csv", slices)
    write("margins.csv", margins)
    write("gamma_peaks.csv", peaks)


def timing(rows):
    events = [
        json.loads(line) for line in (Q / "performance/events.jsonl").read_text().splitlines()
    ]
    sums = {}
    for e in events:
        tag = e["event"]
        if tag in ("long_complete", "precision_veto_check", "replay_for_vjp", "control"):
            sums[tag] = sums.get(tag, 0) + e.get("seconds", e.get("forward_s", 0))
        if tag == "vjp":
            label = "control" if "independent399" in e["path"] else "main"
            key = label + ("_core" if e["name_of_loss"] == "joint" else "_guard")
            sums[key] = sums.get(key, 0) + e["seconds"]
    for key in ("qp_s", "audit_s", "initial_gauss_s", "forward_s", "formal_audit_s"):
        sums[key] = sum((r.get(key) or 0) for r in rows)
    sums["peak_bytes"] = max(
        [e.get("peak_bytes", 0) for e in events]
        + [read(f).get("peak_bytes", 0) for f in MAIN.glob("step_*/try_*/proposal.json")]
    )
    sums["elapsed_since_seal_s"] = max(e["t"] for e in events) - events[0]["t"]
    sums["overlap"] = True
    atomic_json(DEST / "timing.json", sums)


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    data = proposals()
    actual()
    timing(data)
