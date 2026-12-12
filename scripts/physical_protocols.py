"""Matched caps, exact-prefix reuse, and selected-branch continuation."""

import argparse
import time
import traceback

from physical_search import (
    ABS,
    BRANCHES,
    NOMINAL,
    REL,
    ROOT,
    START,
    Branch,
    P,
    atomic_json,
    caps,
    check_limits,
    log,
    read,
    rel,
)


def entries(name):
    return [read(p) for p in sorted((P / "branches" / name / "accepted").glob("*.json"))]


def shared_step(name, idx, parent, radius):
    """An unchanged metric, proposal and admissible prefix need no duplicate BK."""
    base = BRANCHES[name]
    ref = P / "branches" / base / "accepted" / f"step_{idx:02d}.json"
    if not ref.exists():
        return
    entry = read(ref)
    if entry["parent"] != rel(parent) or entry["status"] != "accepted":
        return
    source = ROOT / entry["source"]
    assert read(source / "validation.json")["status"] == "cross_validated"
    limits = caps(name)
    # Changing the pre-QP radius would generate a different proposal.
    if base == "B" and name.endswith("_adaptive") and radius > ABS:
        return
    if name.endswith("_relative"):
        for file in sorted(source.parent.glob("try_*/trust.json")):
            x = read(file)
            if any(x[k] > v for k, v in limits.items()):
                return
    x = read(source / "trust.json")
    if max(check_limits(x, entry["radius"], base, limits).values()) > 1:
        return
    if base == "A" and name.endswith("_adaptive"):
        # A previously cap-rejected direction could be admissible uncapped.
        if any(
            read(f)["reason"] == "step control"
            for f in (ref.parent.parent / "rejected").glob(f"step_{idx:02d}_*.json")
        ):
            return
    dest = P / "branches" / name / "accepted" / ref.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    copy = dict(entry, branch=name, reused=rel(ref), limits=limits)
    atomic_json(dest, copy)
    log("shared_verified", branch=name, index=idx, source=rel(source))
    return copy


def controlled(name, through=26):
    metric = BRANCHES[name]
    assert name != metric
    previous = START
    radius = NOMINAL[metric]
    run = None
    for idx in range(24, through + 1):
        checkpoint = P / "branches" / name / "accepted" / f"step_{idx:02d}.json"
        entry = (
            read(checkpoint) if checkpoint.exists() else shared_step(name, idx, previous, radius)
        )
        if entry is None:
            if run is None:
                run = Branch()
            entry = run.advance(name, idx, previous, radius)
        assert entry["parent"] == rel(previous)
        previous = ROOT / entry["source"]
        radius = entry["next_radius"]
    return previous


def continuation(selection, steps):
    assert selection["status"] == "selected"
    name = selection["source_branch"]
    parent = ROOT / selection["source"]
    assert entries(name)[-1]["source"] == rel(parent)
    idx = selection["index"]
    assert idx >= 26
    run = Branch()
    radius = selection["next_radius"]
    for i in range(idx + 1, idx + 1 + steps):
        if all(
            run.inspect(parent, m, s)["Filon"]["joint"] == 0
            for m, s in ((100000, 7), (100000, 59), (500000, 7), (500000, 59))
        ):
            log("restored_all_positivity", path=rel(parent))
            break
        entry = run.advance("selected", i, parent, radius)
        radius = entry["next_radius"]
        parent = ROOT / entry["source"]
    return parent


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "name", choices=["A_relative", "A_adaptive", "B_relative", "B_adaptive", "selected"]
    )
    p.add_argument("--steps", type=int, default=10)
    args = p.parse_args()
    t = time.perf_counter()
    log("protocol_start", name_of_branch=args.name, relative_caps=REL)
    try:
        if args.name == "selected":
            selection = read(P / "selection.json")
            BRANCHES["selected"] = selection["metric"]
            result = continuation(selection, args.steps)
        else:
            result = controlled(args.name)
        log("protocol_complete", branch=args.name, end=rel(result), seconds=time.perf_counter() - t)
    except BaseException:
        log(
            "interruption",
            branch=args.name,
            seconds=time.perf_counter() - t,
            error=traceback.format_exc(),
        )
        raise
