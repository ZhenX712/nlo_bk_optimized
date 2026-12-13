"""Run expensive independent branches sequentially on the shared GPU."""

import subprocess
import sys
import time

from refiner_archive import Q


def task(script, log):
    with (Q / "performance" / log).open("a") as f:
        res = subprocess.run([sys.executable, script], stdout=f, stderr=subprocess.STDOUT)
    print(script, res.returncode, flush=True)
    return res.returncode


if __name__ == "__main__":
    while not (Q / "positivity/result.json").exists():
        log = (Q / "performance/positivity.log").read_text()
        if log.count("Traceback") > 1:
            raise RuntimeError("positivity run interrupted")
        time.sleep(5)
    with (Q / "performance/long_positivity.log").open("a") as log:
        subprocess.run(
            [sys.executable, "scripts/refiner_long.py", str(Q / "positivity")],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    task("scripts/refiner_strict.py", "strict.log")
    if (Q / "strict/result.json").exists():
        with (Q / "performance/long_strict.log").open("a") as log:
            subprocess.run(
                [sys.executable, "scripts/refiner_long.py", str(Q / "strict")],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
    task("scripts/refiner_run_queue.py", "network_transfer.log")
