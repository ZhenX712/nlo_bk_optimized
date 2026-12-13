"""Complete all unchanged gates before independent branch diagnostics."""

import subprocess
import sys
import time

from physical_amplitude import atomic_json, read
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
        gate = Q / f"gradient_acceptance/100000/results/large_571_y{y}_mc100000.json"
        if read(gate)["status"] == "passed":
            atomic_json(
                out / "skip.json",
                dict(
                    status="additional_control_not_run",
                    reason="Current unchanged gate passed all six directions",
                    source=str(gate),
                    original_failed_record_preserved=True,
                ),
            )
            continue
        result = out / "decomposition.json"
        if result.exists() and read(result)["status"] == "complete":
            continue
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
    with (Q / "performance/frozen_500k_prefix.log").open("a") as f:
        subprocess.run(
            [sys.executable, "scripts/refiner_500k_frozen_prefix.py"],
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    with (Q / "performance/gradient_fresh.log").open("a") as f:
        subprocess.run(
            [sys.executable, "scripts/refiner_fresh_directions.py"],
            stdout=f,
            stderr=subprocess.STDOUT,
        )
