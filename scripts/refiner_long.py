"""Generic existing-replay continuation and separate formal/full-trajectory audits."""

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from physical_amplitude import H, atomic_json, digest, pt, read, saved
from restoration_long import extend


def run(root):
    root = Path(root)
    result = read(root / "result.json")
    source = Path(result["source"])
    if not (source / "accepted.pt").exists():
        print("NO_ACCEPTED_CANDIDATE", root, flush=True)
        return
    out = root / "long"
    out.mkdir(exist_ok=True)

    def event(name, **kw):
        rec = dict(event=name, t=time.time(), **kw)
        with (out / "events.jsonl").open("a") as f:
            f.write(__import__("json").dumps(rec) + chr(10))
        print(rec, flush=True)

    for seed in (7, 59):
        data = pt(saved(source, 500000, seed) / "state.pt")
        plan = pt(saved(source, 500000, seed) / "replay.pt")
        k = np.load(saved(source, 500000, seed) / "formal_spectra.npz")["k"]
        runner = SimpleNamespace(
            bk=plan.config,
            r=data["r"].cuda(),
            rn=data["r"].numpy(),
            kn=k,
            cfg=read(H / "input_provenance.json")["formal_config"],
        )
        label = f"final_seed{seed}"
        extend(runner, source, label, seed=seed, out=out, event=event, checkpoint=source)
        d = out / label
        audit = read(d / "audit.json")
        arr = np.load(d / "trajectory.npz")
        np.testing.assert_array_equal(arr["NrY"][: len(data["y"]) - 1], data["NrY"][:-1])
        atomic_json(
            out / (label + ".json"),
            dict(
                source=str(source),
                maxy=10.0,
                seed=seed,
                MC=500000,
                methods={
                    k: dict(
                        formal_pass=v["formal_pass_observed"],
                        all_positive=v["all_positive"],
                        all_strict=v["all_strict"],
                        negative=sum(z["negative"] for z in v["rows"]),
                        strict=sum(z["strict"] for z in v["rows"]),
                    )
                    for k, v in audit.items()
                    if k in ("Gauss24", "Gauss40")
                },
                sha256={
                    n: digest(d / n)
                    for n in ("trajectory.npz", "audit.json", "spectrum.npz", "provenance.json")
                },
            ),
        )


if __name__ == "__main__":
    run(sys.argv[1])
