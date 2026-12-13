"""Resume missing final audits without replacing any accepted or rejected record."""

import json
import subprocess
import sys
import time
from pathlib import Path

from refiner_archive import Q

if __name__ == "__main__":
    targets = [
        Q / "positivity",
        Q / "strict",
        *[Q / f"network/network_{i}/refinement" for i in (1, 2, 3)],
    ]
    for root in targets:
        while not (root / "result.json").exists():
            if (root / "failure.json").exists():
                break
            time.sleep(5)
        if not (root / "result.json").exists():
            continue
        result = json.loads((root / "result.json").read_text())
        source = Path(result["source"])
        if not (source / "accepted.pt").exists():
            continue
        log = Q / "performance" / ("long_" + root.parent.name + "_" + root.name + ".log")
        with log.open("a") as f:
            subprocess.run(
                [sys.executable, "scripts/refiner_long.py", str(root)],
                stdout=f,
                stderr=subprocess.STDOUT,
            )
