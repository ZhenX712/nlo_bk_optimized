"""Signed contributions, projection counterfactuals and experiment records."""

import csv
import json
from collections import Counter

import numpy as np
from analyze_radial_restoration import write_csv
from physical_amplitude import ROOT, P, atomic_json, read, rel
from physical_comparison import STAGES, work
from physical_protocols import entries

OUT = P / "analysis"


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def collect():
    result = []
    zones = []
    for path in sorted(OUT.glob("*/radial_attribution/step_*/analysis.json")):
        record = read(path)
        p = ROOT / record["source"]
        g = path.parents[2] / "gamma" / path.parent.name
        kkt = read(p / "kkt.json")
        item = record["gamma"]
        groups = read(g / "grouped_removal.json")
        row = dict(
            branch=record["branch"],
            index=record["index"],
            **record["normalized_rows"],
            active_gamma=item["active"],
            peak_r=item["peak"],
            predicted=item["predicted"],
            no_gamma=item["no_gamma"],
            no_Y0_strict=item["no_strict"],
            gamma_omitted_failures=item["omitted"],
            **{x: kkt[x] for x in ("stationarity", "primal", "dual", "complementarity")},
        )
        for key in ("gamma_002_0025", "gamma_1_151", "low_Y"):
            row["without_" + key] = groups[key].get("predicted")
        result.append(row)
        for x in csv_rows(g / "groups.csv"):
            zones.append(dict(branch=record["branch"], index=record["index"], **x))
    write_csv(OUT / "gamma.csv", result)
    write_csv(OUT / "gamma_zones.csv", zones)
    groups = []
    for branch in ("A", "B", "B_adaptive", "B_relative", "selected", "full_selected"):
        if branch == "full_selected":
            if not (P / "selection.json").exists():
                continue
            chain = entries(read(P / "selection.json")["source_branch"]) + entries("selected")
        else:
            chain = entries(branch)
        if not chain:
            continue
        sums = {}
        for entry in chain:
            p = ROOT / entry["source"]
            name = read(p / "acceptance.json")["branch"]
            directory = OUT / name / "radial_attribution" / p.parent.name
            total_abs = float(abs(np.load(directory / "radial.npz")["contribution"]).sum())
            for x in csv_rows(directory / "windows.csv"):
                if x["direction"] != "realized":
                    continue
                r = x["region"]
                vals = sums.setdefault(r, Counter())
                for key in (
                    "favorable_decrease",
                    "adverse_increase",
                    "predicted_loss_change",
                    "absolute_contribution",
                ):
                    vals[key] += float(x[key])
                vals["total_abs"] += total_abs
        for r, a in sums.items():
            groups.append(
                dict(
                    branch=branch,
                    region=r,
                    **a,
                    abs_share=a["absolute_contribution"] / a["total_abs"],
                )
            )
    write_csv(OUT / "regional.csv", groups)


def costs():
    records = []
    times = Counter()
    for f in sorted((P / "branches").glob("*/step_*/try_*/design.json")):
        p = f.parent
        status = "provisional"
        reasons = []
        if (p / "interrupted.json").exists():
            status = "interrupted"
            reasons.append(read(p / "interrupted.json")["reason"])
        if (p / "acceptance.json").exists():
            status = "accepted"
        failure = p.parents[1] / "rejected" / (p.parent.name + "_" + p.name + ".json")
        if failure.exists():
            status = "rejected"
            reasons.append(read(failure)["reason"])
        if (p / "proposal.json").exists():
            x = read(p / "proposal.json")
            if "error" in x:
                reasons.append(x["error"])
            for item in x.get("formal_initial", {}).get("failures", []):
                reasons.append(f"{item['method']} {item['family']} {item['reason']}")
            if x.get("extrema", {}).get("violations"):
                reasons.append(
                    f"r={x['extrema']['r_at_max']} γ′={x['extrema']['maximum_gamma_prime']}"
                )
        if (p / "validation.json").exists():
            for key, v in read(p / "validation.json")["checks"].items():
                if not v["passed"]:
                    for method, z in v["methods"].items():
                        reasons.extend(f"{key}/{method} {reason}" for reason in z["reasons"])
        c, peak = work(p)
        times.update(c)
        records.append(
            dict(
                branch=p.parents[1].name,
                step=int(p.parent.name.split("_")[-1]),
                trial=p.name,
                status=status,
                reason=" | ".join(reasons),
                path=rel(p),
                peak_bytes=peak,
                **{k: c[k] for k in STAGES},
            )
        )
    events = [json.loads(s) for s in (P / "performance/events.jsonl").read_text().splitlines()]
    stop = max(
        e["t"]
        for e in events
        if e["event"] in ("accepted", "long_finished", "diagnostic_complete", "protocol_complete")
    )
    timing = dict(
        first_restore_unix=events[0]["t"],
        last_experiment_unix=stop,
        elapsed_s=stop - events[0]["t"],
        unique_trials=len(records),
        statuses=dict(Counter(a["status"] for a in records)),
        stages_s=dict(times),
        peak_allocated_bytes_per_process=max(a["peak_bytes"] for a in records),
        shared_initial_vjps_s=sum(
            x["seconds"] for x in events if x["event"] == "vjp" and x["path"].endswith("/baseline")
        ),
        additional_replay_s=sum(
            x["forward_s"] for x in events if x["event"] in ("replay_for_vjp", "early_prefix")
        ),
        long_cases_s=sum(x["seconds"] for x in events if x["event"] == "long_complete"),
        long_formal_subset_s=sum(x["seconds"] for x in events if x["event"] == "long_formal"),
        cost_by_diagnostic_s={
            k: sum(
                x["seconds"]
                for x in events
                if x["event"] == "diagnostic_complete" and x["mode"] == k
            )
            for k in ("seed", "direction", "damping", "mechanism")
        },
        inward_probe_s=sum(x["seconds"] for x in events if x["event"] == "inward_diagnostic"),
        inward_cross_validation_s=sum(
            x["dynamic_work_s"] for x in events if x["event"] == "inward_dynamic"
        ),
        failed_qp_replays_s=sum(
            x["seconds"] for x in read(P / "diagnostics/qp_failures/index.json")
        ),
        offline_attribution_s=sum(
            x["seconds"] for x in events if x["event"] == "physical_attribution"
        ),
        overlapping_interrupted_invocations_s=[
            e["seconds"] for e in events if e["event"] == "interruption"
        ],
        note=(
            "Wall-clock stages can overlap across processes. "
            "Time per trial excludes incomplete stages. The elapsed interval includes pauses. "
            "Offline checks and publication are separate."
        ),
    )
    write_csv(OUT / "trials.csv", records)
    atomic_json(OUT / "timing.json", timing)


if __name__ == "__main__":
    collect()
    costs()
