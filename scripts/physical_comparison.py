"""Tabulate inclusive and shared work costs, disturbances, audits, KKT and rejection reasons."""

import argparse
import json
from collections import Counter

import numpy as np
from analyze_radial_restoration import write_csv
from multi_analysis import series
from physical_amplitude import CONFIGS, METHODS, ROOT, START, P, atomic_json, read
from physical_protocols import entries
from physical_search import BRANCHES, REL

OUT = P / "analysis"
STAGES = (
    "qp",
    "initial",
    "initial_Gauss",
    "primary_dynamic",
    "cross_dynamic",
    "formal",
    "core_backward",
    "guards_backward",
    "replay",
)


def work(folder):
    c = Counter()
    peak = 0
    p = folder / "proposal.json"
    if p.exists():
        proposal = read(p)
        c["qp"] = proposal.get("qp_s", proposal.get("seconds", 0.0))
        c["initial"] = proposal.get("audit_s", 0.0)
        c["initial_Gauss"] = proposal.get("formal_initial", {}).get("seconds", 0)
        peak = proposal.get("peak_bytes", 0)
    for rec in folder.glob("mc*/record.json"):
        x = read(rec)
        c["primary_dynamic" if rec.parent.name == "mc100000_seed7" else "cross_dynamic"] += x[
            "forward_s"
        ]
        c["formal"] += x["formal_audit_s"]
        peak = max(peak, x["forward_peak_bytes"])
    for f in (folder / "gradients").glob("*.npz"):
        if ".tmp" in f.name or f.stem.startswith("inward_"):
            continue
        g = np.load(f)
        c["core_backward" if f.stem in ("joint", "early_guard") else "guards_backward"] += float(
            g["seconds"]
        )
        peak = max(peak, int(g["peak_bytes"]))
    return c, peak


def attempts(entry, events):
    folder = ROOT / entry["source"]
    candidates = sorted(folder.parent.glob("try_*"))
    parts = Counter()
    only = Counter()
    peak = 0
    rejects = 0
    interruptions = 0
    for cand in candidates:
        costs, memory = work(cand)
        peak = max(peak, memory)
        parts.update(costs)
        if cand == folder:
            only.update(costs)
        elif (cand / "interrupted.json").exists():
            interruptions += 1
        else:
            rejects += 1
    for ev in events:
        if ev["event"] in ("replay_for_vjp", "early_prefix") and ev["path"] == entry["source"]:
            parts["replay"] += ev["forward_s"]
            only["replay"] += ev["forward_s"]
    # Keep the three-step measurement invariant after continuation. The stage
    # that prepares step 27 was computed after selection on the step-26 state.
    if entry["index"] == 26:
        for counts in (parts, only):
            counts["guards_backward"] = 0.0
            counts["replay"] = 0.0
    if entry["index"] == 27 and entry["branch"] == "selected":
        prep, _ = work(ROOT / entry["parent"])
        replay = sum(
            e["forward_s"]
            for e in events
            if e["event"] == "replay_for_vjp" and e["path"] == entry["parent"]
        )
        for counts in (parts, only):
            counts["guards_backward"] += prep["guards_backward"]
            counts["replay"] += replay
    trust = read(folder / "trust.json")
    proposal = read(folder / "proposal.json")
    kkt = proposal["kkt"]
    row = dict(
        branch=entry["branch"],
        index=entry["index"],
        parent=entry["parent"],
        source=entry["source"],
        alias="reused" in entry,
        metric=trust["metric"],
        radius=entry["radius"],
        next_radius=entry["next_radius"],
        attempts=len(candidates),
        rejections=rejects,
        interrupted=interruptions,
        completed_stage_seconds=sum(parts.values()),
        accepted_stage_seconds=sum(only.values()),
        peak_bytes=peak,
        **{k + "_s": parts[k] for k in STAGES},
        **{
            k: v
            for k, v in trust.items()
            if k not in ("metric", "radius", "ratios", "limits", "within_limits")
        },
        predicted=entry["predicted"],
        actual=entry["actual"],
        rho=entry["rho"],
        joint=entry["loss"][1],
        negatives=entry["counts"][1],
        kkt=max(kkt[k] for k in ("stationarity", "complementarity", "dual", "primal")),
        gamma_active=kkt["families"]["gamma_nonincreasing"],
        retention=proposal["retention"],
    )
    return row


def summary(name, rows):
    last = rows[-1]
    before = ROOT / rows[0]["parent"]
    after = ROOT / last["source"]
    gain = sum(r["actual"] for r in rows)
    n = sum(r["delta_N_L2"] for r in rows)
    cost = sum(r["completed_stage_seconds"] for r in rows)
    success = sum(r["accepted_stage_seconds"] for r in rows)
    guards = rows[-1]["guards_backward_s"]
    net = np.load(after / "candidate.npz")["N_after"] - np.load(before / "candidate.npz")["N_after"]
    values = {}
    for mc, seed in CONFIGS:
        b, a = [series(p, mc, seed) for p in (before, after)]
        values[f"{mc}_{seed}"] = dict(
            loss=a["joint"],
            gain=b["joint"] - a["joint"],
            minimum=a["worst"]["minimum"],
            negatives=a["negative_points"],
            floor=a["below_floor"],
            all_strict=a["all_strict"],
            formal=a["formal_pass_observed"],
            low_strict=[y["strict_decrease_violations"] for y in a["by_y"][:8]],
            Y3=a["by_y"][15]["negative_points"],
        )
    return dict(
        branch=name,
        steps=len(rows),
        source=last["source"],
        aliases=sum(r["alias"] for r in rows),
        work_s=cost,
        successful_s=success,
        work_to_final_gradient_s=cost - guards,
        actual_gain=gain,
        gain_per_ks=gain * 1000 / cost,
        gain_per_success_ks=gain * 1000 / success,
        path_L2=n,
        net_L2=float(np.linalg.norm(net)),
        gain_per_delta=gain / n,
        gain_per_relative=gain / sum(r["relative_L2"] for r in rows),
        max_relative_L2=max(r["relative_L2"] for r in rows),
        max_relative_inf=max(r["relative_Linf"] for r in rows),
        max_kkt=max(r["kkt"] for r in rows),
        rejected=sum(r["rejections"] for r in rows),
        interrupted=sum(r["interrupted"] for r in rows),
        rho_min=min(r["rho"] for r in rows),
        rho_max=max(r["rho"] for r in rows),
        results=values,
    )


def table():
    OUT.mkdir(exist_ok=True, parents=True)
    events = [json.loads(z) for z in (P / "performance/events.jsonl").read_text().splitlines()]
    reports = {}
    index = []
    rows = []
    for name in [*BRANCHES, "selected"]:
        records = entries(name)
        if not records:
            continue
        part = [attempts(a, events) for a in records]
        rows.extend(part)
        reports[name] = summary(name, part)
        index.extend((name, r["index"], ROOT / r["source"]) for r in records if not r.get("reused"))
    if rows:
        write_csv(OUT / "steps.csv", rows)
    atomic_json(OUT / "comparison.json", reports)
    by_y = []
    for name, idx, p in [("start", 23, START), *index]:
        for mc, seed in CONFIGS:
            for method in METHODS:
                a = series(p, mc, seed, method)
                for y in a["by_y"]:
                    by_y.append(
                        dict(
                            branch=name,
                            step=idx,
                            mc=mc,
                            seed=seed,
                            method=method,
                            formal_observed=a["formal_pass_observed"],
                            all_strict=a["all_strict"],
                            all_positive=a["all_positive"],
                            joint=a["joint"],
                            **y,
                        )
                    )
    write_csv(OUT / "rapidity.csv", by_y)
    return reports


def choose(name, rationale, safety):
    reports = table()
    assert all(reports[b]["steps"] >= 3 for b in BRANCHES)
    assert name in BRANCHES
    dest = P / "selection.json"
    if dest.exists():
        raise FileExistsError(dest)
    row = entries(name)[-1]
    assert row["index"] >= 26
    selection = dict(
        status="selected",
        source_branch=name,
        metric=row["metric"],
        source=row["source"],
        index=row["index"],
        next_radius=row["next_radius"],
        safety_limits=safety,
        rationale=rationale,
        comparison=reports,
    )
    atomic_json(dest, selection)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--select", choices=list(BRANCHES))
    parser.add_argument("--rationale")
    parser.add_argument("--relative", action="store_true")
    args = parser.parse_args()
    if args.select:
        assert args.rationale
        choose(args.select, args.rationale, REL if args.relative else {})
    else:
        for name, result in table().items():
            print(
                name,
                *[
                    result[x]
                    for x in (
                        "steps",
                        "actual_gain",
                        "gain_per_ks",
                        "gain_per_delta",
                        "rejected",
                        "max_kkt",
                    )
                ],
            )
