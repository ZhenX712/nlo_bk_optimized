"""Matched-radius Y=0 controls. These proposals can never enter the accepted ledger."""

import argparse
import time

import numpy as np
from numerical_archive import SOURCE, Q, log
from numerical_inputs import BR
from numerical_run import INDEPENDENT
from numerical_search import R32, Margin
from physical_amplitude import atomic_json, read, rel
from physical_search import step_metrics


def probe(control):
    run = Margin()
    parent = SOURCE if control == "legacy36" else INDEPENDENT
    run.set_parent(parent)
    run.local_vjps(parent)
    start = time.monotonic()
    out = Q / "controls" / control / "try_00"
    spec = run.design(R32, out)
    if control == "legacy36":
        # Keep the same gamma separators, original Y0 physical rows and
        # the one measured inward row formerly used in steps 35 and 36.
        spec = run.targets("B", R32)
        spec["margin_5713"] = read(BR / "step_36/try_07/design.json")["targets"]["inward_5713"]
        (out / "reserves.json").rename(out / "unused_reserves.json")
    prop = run.project(out, R32, 1.0, metric="B", reference=spec)
    record = dict(
        parent=rel(parent),
        diagnostic_only=True,
        dynamic_run=False,
        proposal=rel(out),
        passed_initial=prop["passed"],
        error=prop.get("error"),
        predicted=prop.get("predicted"),
    )
    if "predicted" in prop:
        step_metrics(out, "B", R32, {})
        z = np.load(out / "candidate.npz")
        if control != "legacy36":
            run.margins(out)
        if (out / "initial_gauss.npz").exists():
            for method, arr in np.load(out / "initial_gauss.npz").items():
                s = np.diff(arr.ravel()) / run.den + 1.0e-4
                record[method] = dict(
                    failed=np.where(s > 0)[0].tolist(),
                    maximum=float(s.max()),
                    at7595=float(s[7595]),
                )
        record["actual_norm"] = float(np.linalg.norm(z["N_after"] - z["N_before"]))
        record["retention"] = prop["retention"]
    record["seconds"] = time.monotonic() - start
    atomic_json(out / "diagnostic.json", record)
    log("control", **record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("control", choices=("legacy36", "independent399"))
    probe(parser.parse_args().control)
