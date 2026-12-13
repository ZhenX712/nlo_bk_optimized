"""Execute the historical unchanged gate in an independent result directory."""

import os
import shutil
import sys
import time

from physical_amplitude import ROOT, atomic_json, read
from refiner_archive import Q

sys.path.insert(0, str(ROOT))
from scripts.run_large_acceptance import validate_horizons

if __name__ == "__main__":
    sample = int(sys.argv[1])
    dest = Q / "gradient_acceptance" / str(sample)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "completed.json").exists():
        print("KEEP completed independent gate", dest, flush=True)
        raise SystemExit(0)
    (dest / "results").mkdir(exist_ok=True)
    for y in (2, 4, 10):
        stem = f"large_571_y{y}_mc{sample}"
        for ext in (".json", ".replay.pt", ".trajectory.pt"):
            src = ROOT / "results" / (stem + ext)
            out = dest / "results" / src.name
            if not out.exists():
                shutil.copy2(src, out)
    start = time.time()
    os.chdir(dest)
    try:
        validate_horizons(sample, [2e-5])
    except BaseException as exc:
        atomic_json(dest / "interrupted.json", dict(error=repr(exc), seconds=time.time() - start))
        raise
    atomic_json(
        dest / "completed.json",
        dict(
            seconds=time.time() - start,
            samples=sample,
            statuses={
                str(y): read(dest / f"results/large_571_y{y}_mc{sample}.json")["status"]
                for y in (2, 4, 10)
            },
            gate_changed=False,
        ),
    )
