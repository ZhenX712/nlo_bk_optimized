"""Continue exact 500k prefixes and independently audit all 51 slices."""

import argparse
import traceback

import numpy as np
from multi_controls import support
from multi_long import long_case
from numerical_archive import ARCHIVE, Q, log
from physical_amplitude import ROOT, H, atomic_json, read
from physical_long import check


def run(source, label):
    root = Q / "long_rapidity_validation"
    root.mkdir(parents=True, exist_ok=True)
    cfg = read(H / "input_provenance.json")["formal_config"]
    for seed in (7, 59):
        name = f"{label}_seed{seed}"
        target = root / name
        long_case(source, name, seed, destination=root, event=log)
        report = check(target, source, seed)
        original = np.load(ARCHIVE / f"selected_36_seed{seed}/spectrum.npz")
        new = np.load(target / "spectrum.npz")
        for key, m in report["methods"].items():
            flags = [support(new["k"], x[key], cfg) for x in (original, new)]
            m.pop("changes")
            m["vs36"] = {
                kind: dict(
                    added=np.argwhere(mask & ~flags[0][kind]).tolist(),
                    removed=np.argwhere(~mask & flags[0][kind]).tolist(),
                )
                for kind, mask in flags[1].items()
            }
            log(
                "long_audit",
                name_of_run=name,
                method=key,
                **{k: v for k, v in m.items() if k != "vs36"},
            )
        atomic_json(root / (name + ".json"), report)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("source")
    args.add_argument("label")
    options = args.parse_args()
    try:
        run(ROOT / options.source, options.label)
    except BaseException:
        log("interruption", task="long", error=traceback.format_exc())
        raise
