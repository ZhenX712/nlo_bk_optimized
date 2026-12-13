import subprocess
import sys
import time
from pathlib import Path

Q = Path(__file__).resolve().parents[1] / "results/spectral_refiner"

if __name__ == "__main__":
    if (Q / "network/network_5/strict_review/radial_1141/replay.pt").exists():
        with (Q / "performance/rhs_grid_diagnostic.log").open("a") as f:
            subprocess.run(
                [sys.executable, "scripts/refiner_rhs_grid_diagnostic.py"],
                stdout=f,
                stderr=subprocess.STDOUT,
            )
    while not (Q / "strict/result.json").exists():
        if (Q / "strict/failure.json").exists():
            break
        time.sleep(5)
    with (Q / "performance/strict_long.log").open("a") as f:
        if (Q / "strict/result.json").exists():
            subprocess.run(
                [sys.executable, "scripts/refiner_long.py", str(Q / "strict")],
                stdout=f,
                stderr=subprocess.STDOUT,
            )
    with (Q / "performance/smoothness.log").open("a") as f:
        subprocess.run(
            [sys.executable, "scripts/refiner_smoothness.py"], stdout=f, stderr=subprocess.STDOUT
        )
    if (Q / "smooth_refinement/result.json").exists():
        with (Q / "performance/smooth_long.log").open("a") as f:
            subprocess.run(
                [sys.executable, "scripts/refiner_long.py", str(Q / "smooth_refinement")],
                stdout=f,
                stderr=subprocess.STDOUT,
            )
    for i in (1, 2, 3):
        root = Q / f"network/network_{i}/refinement"
        while not (root / "result.json").exists() and not (root / "failure.json").exists():
            time.sleep(5)
        if (root / "result.json").exists():
            with (Q / f"performance/network_{i}_long.log").open("a") as f:
                subprocess.run(
                    [sys.executable, "scripts/refiner_long.py", str(root)],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                )
