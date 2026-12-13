"""Finish the active failure diagnostic, then prioritize the remaining failed cases."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

Q = Path(__file__).resolve().parents[1] / "results/spectral_refiner"

if __name__ == "__main__":
    current = Q / "gradient_acceptance/frozen/y2/decomposition.json"
    while not current.exists() or json.loads(current.read_text())["status"] != "complete":
        if current.with_name("failure.txt").exists():
            break
        time.sleep(5)
    parent = 1246728
    command = Path(f"/proc/{parent}/cmdline")
    if command.exists() and b"refiner_gradient_queue.py" in command.read_bytes():
        os.kill(parent, signal.SIGTERM)
    stopped = []
    for file in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            cmd = file.read_bytes()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if b"scripts/diagnose_frozen_masks.py" in cmd and any(
            str(Q / f"gradient_acceptance/frozen/y{y}").encode() in cmd for y in (4, 10)
        ):
            pid = int(file.parent.name)
            os.kill(pid, signal.SIGTERM)
            stopped.append(pid)
    for y in (4, 10):
        folder = Q / f"gradient_acceptance/frozen/y{y}"
        old = folder / "decomposition.json"
        if old.exists():
            old.rename(folder / "decomposition_unfinished_control.json")
    (Q / "performance/gradient_controller_handoff.json").write_text(
        json.dumps(
            dict(
                t=time.time(),
                previous_parent=parent,
                stopped_passed_controls=stopped,
                reason=(
                    "Current 100k Y4/Y10 gate passed six directions; preserve their evidence "
                    "and focus frozen diagnostics on remaining failures"
                ),
                gate_or_threshold_changed=False,
            ),
            indent=2,
        )
        + "\n"
    )
    with (Q / "performance/gradient_handoff.log").open("a") as stream:
        subprocess.run(
            [sys.executable, "scripts/refiner_gradient_queue.py"],
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
