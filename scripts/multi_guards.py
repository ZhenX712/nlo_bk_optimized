"""Sparse protection gradients for restored or deteriorating near-active slices."""

import argparse
import time
import traceback

import torch
from multi_rapidity import CONFIGS, ROOT, M, event, read, rel, saved, terms


def required(old, new):
    # Use the nonlinear all-index guard for every slice. Add a local supporting
    # half-space at a first crossing or a shrinking small positive margin.
    requests = []
    for i, (a, b) in enumerate(zip(old["by_y"], new["by_y"], strict=True)):
        if i == 0:
            continue
        v = b["positive_residual_max"]
        if -0.02 <= v <= 0 and (a["below_floor"] or a["positive_residual_max"] < v):
            requests.append((i, "positive"))
        if i in (2, 3, 4) and -0.02 <= b["slope_max"] <= 0 and a["slope_max"] < b["slope_max"]:
            requests.append((i, "shape"))
    return requests


def missing(path):
    parent = ROOT / read(path / "design.json")["parent"]
    old, new = [read(saved(p, *CONFIGS[0]) / "audit.json")["Filon"] for p in (parent, path)]
    return [
        (i, kind)
        for i, kind in required(old, new)
        if not (path / "gradients" / f"guard_{kind}_{i:02d}.npz").exists()
    ]


def protect(run, path):
    requests = missing(path)
    if not requests:
        return
    n, f, s = run.graph_for(path)
    assert torch.equal(n.detach(), run.n)
    _, _, slopes, res = terms(s, run.obj)
    for i, kind in requests:
        value = (res if kind == "positive" else slopes)[i].max()
        run.vjp(path, n, f, s, f"guard_{kind}_{i:02d}", value, i)
    event("supporting_rows", path=rel(path), requests=requests)


def monitor():
    # For an already-running continuation only. Normal sequential use calls
    # protect() directly at the time the accepted joint VJP is computed.
    import numpy as np
    from multi_rapidity_search import Search

    while not (M / "performance/search_done").exists():
        for f in sorted((M / "proposals").glob("step_*/try_*/validation.json")):
            path = f.parent
            if path.parent.name == "step_23":
                continue
            if (M / "accepted_updates" / (path.parent.name + ".json")).exists():
                continue
            if read(f)["status"] == "rejected":
                continue
            if not read(f)["checks"].get("100000_7", {}).get("passed"):
                continue
            if not missing(path):
                continue
            run = Search()
            z = np.load(path / "candidate.npz")
            with torch.no_grad():
                run.model.logits.copy_(torch.from_numpy(z["logits"]).cuda())
            run.n = run.model().detach()
            run.jac = torch.autograd.grad(run.model().sum(), run.model.logits)[0]
            protect(run, path)
            del run
            torch.cuda.empty_cache()
        if (M / "accepted_updates/step_23.json").exists():
            break
        time.sleep(20)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--watch-running", required=True, action="store_true")
    p.parse_args()
    try:
        monitor()
    except BaseException:
        event("interrupted", source="protection", error=traceback.format_exc())
        raise
