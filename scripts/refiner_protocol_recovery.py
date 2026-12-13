"""Repeat only outputs invalidated by implicit fixed-RK wrapper defaults."""

import subprocess
import sys

from physical_amplitude import atomic_json, read
from refiner_archive import Q


def task(script, args, log):
    with (Q / "performance" / log).open("a") as f:
        result = subprocess.run([sys.executable, script, *args], stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{script} exited {result.returncode}")


if __name__ == "__main__":
    task("scripts/refiner_regression_fresh.py", [], "fresh_interface_regression.log")
    task("scripts/refiner_network_extension.py", [], "network_extension_adaptive.log")
    task(
        "scripts/refiner_smoothness.py",
        ["--network", "1", "2", "3"],
        "network_smoothness_adaptive.log",
    )
    from refiner_smoothness import run

    run()
    review = Q / "network/network_5/strict_review/validation.json"
    if review.exists() and read(review).get("approved") == 0:
        task("scripts/refiner_grid_escalation.py", [], "grid500k_adaptive.log")
    if (Q / "network/network_5/strict_review/radial_1141/replay.pt").exists():
        task("scripts/refiner_rhs_grid_diagnostic.py", [], "rhs_grid_adaptive.log")
    atomic_json(
        Q / "performance/protocol_recovery_completed.json",
        dict(method="adaptive", status="complete"),
    )
