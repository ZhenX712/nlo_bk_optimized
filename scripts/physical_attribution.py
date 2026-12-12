"""Offline diagnostics on unique accepted directions. Never supplies a direction to the solver."""

import argparse
import time
import traceback

import numpy as np
from analyze_radial_restoration import partition_statistics, write_csv
from multi_analysis import positions
from physical_amplitude import ROOT, START, P, atomic_json, log, read, rel
from restoration_attribution import radial, windows

OUT = P / "analysis"


def groups(r):
    return {
        "lt_001": r < 0.01,
        "002_0025": (r >= 0.020) & (r <= 0.025),
        "lt_1": r < 1,
        "1_151": (r >= 1) & (r <= 1.51),
        "1_4": (r >= 1) & (r <= 4),
        "ge_10": r >= 10,
    }


def rank(p, rows):
    sizes = read(p / "qp.json")["constraint_family_sizes"]
    offsets = dict(zip(sizes, np.cumsum([0, *list(sizes.values())[:-1]]), strict=True))
    with np.load(p / "qp.working_qp.npz") as q:
        lookup = dict(zip(q["indices"], q["A"], strict=True))
    a = np.array(
        [
            lookup[offsets[row["family"]] + row["index"]]
            if row["family"] != "box"
            else np.eye(566)[row["index"]]
            for row in rows
        ]
    )
    if not len(a):
        return dict(active=0, rank=0)
    s = np.linalg.svd(a / np.linalg.norm(a, axis=1, keepdims=True), compute_uv=False)
    tol = s[0] * max(a.shape) * np.finfo(float).eps
    return dict(
        active=len(rows),
        rank=int((s > tol).sum()),
        sv_min=float(s[-1]),
        sv_max=float(s[0]),
        threshold=float(tol),
        condition=float(s[0] / s[-1]) if s[-1] else None,
    )


def analyze(p):
    t = time.perf_counter()
    rec = read(p / "acceptance.json")
    i = rec["index"]
    branch = rec["branch"]
    root = OUT / branch
    key = f"step_{i:02d}"
    out = root / "radial_attribution" / key
    if (out / "analysis.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    radial(p, key, np.load(START / "candidate.npz")["N_after"], out=out.parent)
    x = np.load(out / "radial.npz")
    roles = {
        "amplitude_unprojected": -np.square(x["G"]) * (x["jacobian"] > 0),
        "logits_unprojected": -np.square(x["Gz"]),
        "metric_unprojected": x["Gz"] * x["raw"],
        "projected_linear": x["Gz"] * x["projected"],
        "realized": x["contribution"],
    }
    stats = []
    for name, c in roles.items():
        for label, mask in groups(x["r"]).items():
            stats.append(
                dict(direction=name, **partition_statistics(c, {label: mask, "other": ~mask})[0])
            )
    write_csv(out / "windows.csv", stats)
    fields, _, constraints = positions(i, p, root=root)
    g = []
    for label, mask in groups(np.array([a["r"] for a in constraints])).items():
        a = [row for ok, row in zip(mask, constraints, strict=True) if ok]
        g.append(
            dict(
                region=label,
                n=len(a),
                scaled=sum(row["dual_scaled"] for row in a),
                dual_p=sum(row["dual_p"] for row in a),
                violated=sum(int(row["raw_linear_excess"] > 0) for row in a),
                raw_max_prime_change=max((row["linear_prime_raw"] for row in a), default=None),
                projected_max_prime_change=max(
                    (row["linear_prime_projected"] for row in a), default=None
                ),
                actual_max_prime_change=max((row["prime_delta"] for row in a), default=None),
            )
        )
    write_csv(root / "gamma" / key / "groups.csv", g)
    summary = dict(
        branch=branch,
        index=i,
        source=rel(p),
        windows={k: windows(x["r"], v) for k, v in roles.items()},
        gamma=fields,
        normalized_rows=rank(p, read(p / "kkt.json")["rows"]),
        seconds=time.perf_counter() - t,
    )
    atomic_json(out / "analysis.json", summary)
    log("physical_attribution", branch=branch, index=i, seconds=summary["seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    try:
        while True:
            for path in sorted((P / "branches").glob("*/accepted/*.json")):
                entry = read(path)
                if "reused" not in entry:
                    analyze(ROOT / entry["source"])
            if not args.watch or (OUT / "stop_watch").exists():
                break
            time.sleep(30)
    except BaseException:
        log("analysis_failed", error=traceback.format_exc())
        raise
