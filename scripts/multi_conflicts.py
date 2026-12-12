"""Compare first-order predictions with the separately reevaluated spectra."""

import numpy as np
from analyze_radial_restoration import write_csv
from multi_analysis import OUT, chain, series
from multi_rapidity import BASE, M, atomic_json, read
from multi_tables import csv_rows


def measure(s, name):
    if name == "positive_sum":
        return sum(y["positivity"] for y in s["by_y"])
    if name == "joint":
        return s["joint"]
    if name == "early":
        return s["low_shape"]
    if name == "worst_point":
        return -s["worst"]["minimum"]
    if name == "worst_band":
        return None  # Fixed window and moving interval need distinct audits.
    field, idx = name.rsplit("_", 1)
    key = {
        "positive": "positivity",
        "shape": "shape",
        "guard_positive": "positive_residual_max",
        "guard_shape": "slope_max",
    }[field]
    return s["by_y"][int(idx)][key]


def main():
    paths = chain()
    start = series(BASE)
    updated = series(paths[14])
    records = csv_rows(OUT / "gradient_summary.csv")
    ids = [f"positive_{i:02d}" for i, y in enumerate(start["by_y"]) if y["below_floor"]]
    minima = {}
    for key in ("logits", "N0"):
        cos = {a["name"]: a for a in csv_rows(OUT / f"cosine_{key}.csv")}
        value, u, v = min((float(cos[u][v]), u, v) for j, u in enumerate(ids) for v in ids[j + 1 :])
        minima[key] = dict(value=value, first=u, second=v)
        for row in records:
            name = row["name"]
            row[f"{key}_cos_joint"] = cos[name]["joint"]
            row[f"{key}_cos_early"] = cos[name]["early"]
            before = measure(start, name)
            if before is not None:
                np.testing.assert_allclose(float(row["value"]), before, rtol=1e-13)
            row["dynamic_gain"] = None if before is None else before - measure(updated, name)
    write_csv(OUT / "first_step_conflicts.csv", records)
    summary = []
    slices = []
    for i, p in list(paths.items())[1:]:
        name = f"step_{i:02d}"
        record = read(M / "accepted_updates" / (name + ".json"))
        location = OUT / "directions" / name
        diag = read(location / "audit.json")
        np.testing.assert_allclose(diag["joint_vjp"], record["predicted"], rtol=1e-12, atol=0)
        current = csv_rows(location / "slices.csv")
        assert len(current) == 16
        for row in current:
            j = round(float(row["y"]) * 5)
            actual = (
                series(paths[i - 1])["by_y"][j]["positivity"] - series(p)["by_y"][j]["positivity"]
            )
            assert actual == float(row["positivity_actual"])
        summary.append(
            dict(
                **diag,
                rho=record["rho"],
                radius=record["radius"],
                occupancy=record["ratio"],
                all_slices_nonworse=all(float(a["positivity_actual"]) >= 0 for a in current),
            )
        )
        slices.extend(current)
    write_csv(OUT / "directional_checks.csv", summary)
    write_csv(OUT / "slice_predictions.csv", slices)
    atomic_json(
        OUT / "conflicts.json",
        dict(
            min_positive_cosine=minima,
            max_joint_replay_relative_gap=max(a["relative_gap"] for a in summary),
            slice_count=len(slices),
            joint_closure=read(BASE / "gradients/closure.json"),
        ),
    )


if __name__ == "__main__":
    main()
