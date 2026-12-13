"""Resume final audits and fresh directional diagnostics after the primary jobs."""

import json
import subprocess
import sys
import time
from pathlib import Path

Q = Path(__file__).resolve().parents[1] / "results/spectral_refiner"


if __name__ == "__main__":
    root = Q / "positivity"
    if (root / "result.json").exists() and not (root / "long/final_seed59.json").exists():
        with (Q / "performance/coarse_long_recovery.log").open("a") as log:
            subprocess.run(
                [sys.executable, "scripts/refiner_long.py", str(root)],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
    while not (Q / "gradient_acceptance/100000/completed.json").exists():
        if (Q / "gradient_acceptance/100000/interrupted.json").exists():
            raise RuntimeError("Historical gate interrupted; resume its saved records first")
        time.sleep(5)
    final = Q / "gradient_acceptance/frozen/y10"
    while not (final / "failure.txt").exists() and not (final / "skip.json").exists():
        result = final / "decomposition.json"
        if result.exists() and json.loads(result.read_text())["status"] == "complete":
            break
        time.sleep(5)
    with (Q / "performance/frozen_500k_prefix.log").open("a") as log:
        subprocess.run(
            [sys.executable, "scripts/refiner_500k_frozen_prefix.py"],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    with (Q / "performance/gradient_fresh.log").open("a") as log:
        subprocess.run(
            [sys.executable, "scripts/refiner_fresh_directions.py"],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
