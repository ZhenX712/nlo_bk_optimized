"""500k two-seed extensions, formal and experimental audits against the same step-23 seed."""

import argparse
import time
import traceback

import numpy as np
from analyze_radial_restoration import write_csv
from multi_controls import support
from multi_long import LONG, long_case
from physical_amplitude import ROOT, START, H, P, atomic_json, digest, log, read, rel, saved
from physical_protocols import entries
from restoration_long import audit_grid

OUT = P / "long_rapidity_validation"


def check(folder, p, seed):
    cfg = read(H / "input_provenance.json")["formal_config"]
    prov = read(folder / "provenance.json")
    assert prov["MC"] == 500000 and prov["seed"] == seed and prov["C2"] == 0.77971565338098747
    d = saved(p, 500000, seed)
    assert prov["source"] == rel(d) and prov["verified_exact_reconstructed_output"]
    data = np.load(folder / "trajectory.npz")
    short = np.load(d / "state.npz")
    for k in ("y", "NrY"):
        np.testing.assert_array_equal(data[k][:15], short[k][:15])
    y = data["y"]
    archive = np.load(folder / "spectrum.npz")
    k = archive["k"]
    np.testing.assert_array_equal(k, data["k"])
    np.testing.assert_array_equal(y, archive["y"])
    assert len(y) == 51 and round(float(y[-1]), 12) == 10.0 and len(k) == 8002
    before = np.load(LONG / f"step_23_seed{seed}" / "spectrum.npz")
    np.testing.assert_array_equal(y, before["y"])
    np.testing.assert_array_equal(k, before["k"])
    results = {}
    for method in ("Gauss24", "Gauss40"):
        spectrum = archive[method]
        assert np.isfinite(spectrum).all() and spectrum.dtype == np.float64
        record = audit_grid(y, k, spectrum, cfg)
        assert record == read(folder / "audit.json")[method]
        flags = support(k, spectrum, cfg)
        prev = support(k, before[method], cfg)
        changes = []
        for kind, mask in flags.items():
            for iy, ix in zip(*np.where(mask != prev[kind]), strict=True):
                changes.append(
                    dict(
                        kind=kind,
                        y=round(float(y[iy]), 1),
                        ik=int(ix),
                        k=float(k[ix]),
                        introduced=bool(mask[iy, ix]),
                    )
                )
        rows = record["rows"]
        results[method] = dict(
            negative=sum(a["negative"] for a in rows),
            below_floor=sum(a["below_floor"] for a in rows),
            strict=sum(a["strict"] for a in rows),
            rising=sum(a["rising"] for a in rows),
            flat=sum(a["flat"] for a in rows),
            strict_above3=sum(a["strict"] for a in rows[16:]),
            negative_above3=sum(a["negative"] for a in rows[16:]),
            strict32=rows[16]["strict"],
            strict34=rows[17]["strict"],
            formal={str(i / 5): rows[i]["original_fail"] for i in (0, 10, 20, 40, 50)},
            formal_pass=record["formal_pass_observed"],
            changes=changes,
        )
    return dict(
        config=[500000, seed],
        source=rel(folder),
        short=rel(d),
        exact_prefix=15,
        endpoint_Y3_max_abs=float(abs(data["NrY"][15] - short["NrY"][15]).max()),
        methods=results,
        sha256={
            x: digest(folder / x)
            for x in ("audit.json", "trajectory.npz", "spectrum.npz", "provenance.json")
        },
    )


def run(name):
    OUT.mkdir(parents=True, exist_ok=True)
    if name == "baseline":
        p = START
        tag = "step_23"
    else:
        entry = entries(name)[-1]
        p = ROOT / entry["source"]
        tag = f"{name}_{entry['index']:02d}"
    for seed in (7, 59):
        label = tag + f"_seed{seed}"
        if p == START:
            folder = LONG / label
        else:
            folder = OUT / label
            if not (folder / "audit.json").exists():
                long_case(p, label, seed, destination=OUT, event=log)
        result = check(folder, p, seed)
        result["reused"] = p == START
        atomic_json(OUT / (label + ".json"), result)
        log(
            "long_checked",
            case=label,
            negative=result["methods"]["Gauss40"]["negative"],
            strict=result["methods"]["Gauss40"]["strict"],
        )
    rows = []
    for f in sorted(OUT.glob("*_seed*.json")):
        rec = read(f)
        for method, a in rec["methods"].items():
            rows.append(
                dict(
                    case=f.stem,
                    method=method,
                    **{k: v for k, v in a.items() if k != "changes"},
                    introduced=sum(z["introduced"] for z in a["changes"]),
                    cleared=sum(not z["introduced"] for z in a["changes"]),
                )
            )
    write_csv(OUT / "summary.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("branches", nargs="+")
    for name in parser.parse_args().branches:
        t = time.perf_counter()
        try:
            run(name)
            log("long_finished", branch=name, seconds=time.perf_counter() - t)
        except BaseException:
            log("long_failed", branch=name, error=traceback.format_exc())
            raise
