"""Complete all unchanged gates before independent branch diagnostics."""

import subprocess
import sys
import time

from refiner_archive import Q

if __name__ == "__main__":
    while not (Q / "gradient_acceptance/500000/completed.json").exists():
        if (Q / "gradient_acceptance/500000/interrupted.json").exists():
            raise RuntimeError("500k gate interrupted")
        time.sleep(5)
    with (Q / "performance/gradient100k.log").open("a") as f:
        res = subprocess.run(
            [sys.executable, "scripts/refiner_gradient_acceptance.py", "100000"],
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    if res.returncode:
        raise RuntimeError("100k gate interrupted")
    for y in (2, 4, 10):
        out = Q / "gradient_acceptance/frozen" / f"y{y}"
        out.mkdir(parents=True, exist_ok=True)
        with (Q / "performance" / f"frozen_y{y}.log").open("a") as f:
            subprocess.run(
                [
                    sys.executable,
                    "scripts/diagnose_frozen_masks.py",
                    "--stem",
                    str(Q / f"gradient_acceptance/100000/results/large_571_y{y}_mc100000"),
                    "--output",
                    str(out),
                    "--eps",
                    "0.00002",
                    "0.00001",
                ],
                stdout=f,
                stderr=subprocess.STDOUT,
            )
    with (Q / "performance/gradient_fresh.log").open("a") as f:
        subprocess.run(
            [sys.executable, "scripts/refiner_fresh_directions.py"],
            stdout=f,
            stderr=subprocess.STDOUT,
        )
