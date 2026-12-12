"""After an exhausted trial series, retry the saved parent radius with the validated inward row."""

import time
import traceback

from physical_amplitude import ROOT, P, atomic_json, log, read, rel
from physical_inward import OUT, Inward
from physical_protocols import entries
from physical_search import BRANCHES


def run():
    config = read(P / "selection.json")
    assert config["metric"] == "B" and read(OUT / "dynamic.json")["status"] == "cross_validated"
    BRANCHES["selected"] = "B"
    search = Inward()
    dest = P / "branches/selected"
    first = dest / "recovery.json"
    if not first.exists():
        previous = entries("selected")[-1]
        idx = previous["index"] + 1
        assert idx in (35, 36)
        # The original attempts are immutable. This retry changes the direction
        # constraints, never the physical bounds or saved accepted trust radius.
        for j in range(14):
            f = dest / "rejected" / f"step_{idx:02d}_try_{j:02d}.json"
            assert read(f)["parent"] == previous["source"]
        atomic_json(
            first,
            dict(
                step=idx,
                first_attempt=14,
                parent=previous["source"],
                radius=previous["next_radius"],
                diagnostic=rel(OUT / "dynamic.json"),
                reason="After 14 rejections add an inward Y0 row at interval 5713.",
            ),
        )
    spec = read(first)
    previous = ROOT / spec["parent"]
    radius = spec["radius"]
    for idx in range(spec["step"], 37):
        record = dest / f"accepted/step_{idx:02d}.json"
        if not record.exists():
            search.prepare(previous, previous)
            search.first_attempt = spec["first_attempt"] if idx == spec["step"] else 0
            log(
                "support_recovery",
                parent=rel(previous),
                radius=radius,
                step=idx,
                first=search.first_attempt,
                design=read(previous / "design_inward.json"),
            )
        entry = search.advance("selected", idx, previous, radius)
        previous = ROOT / entry["source"]
        radius = entry["next_radius"]
    return previous


if __name__ == "__main__":
    start = time.perf_counter()
    try:
        result = run()
        log(
            "protocol_complete",
            branch="selected",
            end=rel(result),
            seconds=time.perf_counter() - start,
        )
    except BaseException:
        log(
            "interruption",
            branch="selected",
            error=traceback.format_exc(),
            seconds=time.perf_counter() - start,
        )
        raise
