"""Rebuild experimental evidence without submitting any optimization proposal."""

import argparse
import time

from multi_analysis import chain, positions
from multi_analysis import main as analyse
from multi_conflicts import main as conflicts
from multi_controls import long_table, metric
from multi_mechanism import early_trace
from multi_rapidity import M, event
from multi_tables import evolution_figures, overview, timing_ledger
from verify_multi_rapidity import verify


def one_round():
    t = time.perf_counter()
    for i, p in chain().items():
        if i == 13 or (M / f"gamma/step_{i:02d}/grouped_removal.json").exists():
            continue
        positions(i, p)
        event("working_set_counterfactual", step=i, seconds=time.perf_counter() - t)
        t = time.perf_counter()


def finish():
    steps = chain()
    verify()
    analyse()
    early_trace()
    metric()
    overview(steps)
    evolution_figures(steps)
    conflicts()
    long_table(steps)
    timing_ledger(steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    if args.watch:
        while True:
            one_round()
            if (M / "performance/search_done").exists() or max(chain()) >= 23:
                break
            time.sleep(30)
    else:
        finish()
