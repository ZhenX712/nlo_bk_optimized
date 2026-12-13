"""Account measured operations from events, without counting copied checkpoints twice."""

import json
from collections import defaultdict

from physical_amplitude import atomic_json
from refiner_archive import Q


def run():
    totals = defaultdict(float)
    counts = defaultdict(int)
    peaks = []
    clocks = []
    longitudinal = {}
    for file in Q.glob("**/events.jsonl"):
        if any(p.startswith("protocol_invalid_") for p in file.parts):
            continue
        if any(a in file.parts for a in ("regression41", "start", "network_selection_v1")):
            continue
        for line in file.read_text().splitlines():
            entry = json.loads(line)
            clocks.append(entry["t"])
            kind = entry["event"]
            if kind in ("forward_done", "replay_for_vjp") and "forward_s" in entry:
                totals[kind] += entry["forward_s"]
                counts[kind] += 1
            if kind in ("vjp", "formal_done", "long_formal"):
                totals[kind] += entry["seconds"]
                counts[kind] += 1
            if kind == "long_checkpoint":
                longitudinal[(str(file), entry["label"])] = max(
                    longitudinal.get((str(file), entry["label"]), 0), entry["elapsed"]
                )
            for key in ("peak_bytes", "forward_peak_bytes"):
                if key in entry:
                    peaks.append(entry[key])
    totals["long_forward"] = sum(longitudinal.values())
    counts["long_forward"] = len(longitudinal)
    qp = []
    for file in Q.glob("**/proposal.json"):
        if any(p.startswith("protocol_invalid_") for p in file.parts):
            continue
        if any(a in file.parts for a in ("regression41", "start", "network_selection_v1")):
            continue
        a = json.loads(file.read_text())
        if "qp_s" in a:
            qp.append(a["qp_s"])
    totals["QP"] = sum(qp)
    counts["QP"] = len(qp)
    dis = []
    for file in Q.glob("network/**/theory_points.jsonl"):
        dis.extend(json.loads(line)["seconds"] for line in file.read_text().splitlines())
    totals["direct_DIS_points"] = sum(dis)
    counts["direct_DIS_points"] = len(dis)
    invalid = {}
    for file in Q.glob("protocol_invalid_*/**/theory_points.jsonl"):
        invalid[str(file.relative_to(Q))] = sum(
            json.loads(line)["seconds"] for line in file.read_text().splitlines()
        )
    for file in Q.glob("protocol_invalid_*/**/timing.json"):
        record = json.loads(file.read_text())
        invalid[str(file.relative_to(Q))] = record.get("seconds")
    gradient = {}
    for file in Q.glob("gradient_acceptance/*/completed.json"):
        gradient[str(file.relative_to(Q))] = json.loads(file.read_text())["seconds"]
    for file in Q.glob("gradient_acceptance/frozen*/**/decomposition.json"):
        a = json.loads(file.read_text())
        if a.get("status") == "complete":
            gradient[str(file.relative_to(Q))] = a["total_s"]
    for file in Q.glob("gradient_acceptance/fresh/mc*_y*.json"):
        if file.name.endswith(".progress.json"):
            continue
        gradient[str(file.relative_to(Q))] = json.loads(file.read_text())["seconds"]
    matched = {}
    for file in Q.glob("gradient_acceptance/matched_dynamic/mc*_y*.json"):
        a = json.loads(file.read_text())
        matched[a["samples"]] = max(matched.get(a["samples"], 0), a["seconds_shared_job"])
    for mc, seconds in matched.items():
        gradient[f"matched_dynamic_shared_{mc}"] = seconds
    atomic_json(
        Q / "analysis/runtime.json",
        dict(
            seconds=dict(totals),
            operations=dict(counts),
            maximum_recorded_Torch_bytes=max(peaks, default=0),
            event_span_seconds=max(clocks) - min(clocks) if clocks else None,
            independent_gradient_jobs_seconds=gradient,
            invalid_protocol_operation_seconds=invalid,
            limitation=(
                "Concurrent operation times do not add to wall time; active operations, tests, "
                "precision jobs and preflight have separate logs. Coarse acceptance.seconds "
                "omits its earlier work; event records are used instead."
            ),
        ),
    )


if __name__ == "__main__":
    run()
