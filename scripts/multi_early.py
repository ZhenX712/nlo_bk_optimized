"""Early-slice active edge VJPs. No differentiation of adaptive decisions."""

import time
from dataclasses import replace

import numpy as np
import torch
from multi_rapidity import CONFIGS, atomic_json, base, event, pt, read, rel, saved


def edge_vjps(run, path, *, baseline=False):
    out = path / "gradients"
    if (out / "edges.json").exists():
        return read(out / "edges.json")
    t = time.perf_counter()
    data = pt(saved(path, *CONFIGS[0]) / "state.pt")
    starts = []
    ends = []
    peaks = []
    # The first correction used the three spectra available at that time.
    # All four configurations are always required at the acceptance gate.
    for mc, seed in CONFIGS[:3] if baseline else CONFIGS:
        file = saved(path, mc, seed) / "state.npz"
        if not file.exists():
            continue
        s = torch.from_numpy(np.load(file)["spectrum"][1]).cuda()
        slope = base.strict_slope_residuals(s[None, :], run.obj)[0]
        w = torch.where(slope > 0)[0]
        peaks.append((int(slope.argmax()), float(slope.max())))
        if len(w):
            starts.append(max(0, int(w.min()) - 1))
            ends.append(min(len(slope) - 1, int(w.max()) + 1))
    ids = set()
    for a in [starts, ends]:
        if a:
            ids.update([min(a), max(a)])
    centers = []
    if starts and not baseline:
        centers = [max(peaks, key=lambda p: p[1])[0]]
        ids.update(centers)
    if run.graph and run.graph[0] == path:
        _, n, f, s = run.graph
    else:
        n = run.n.clone().requires_grad_()
        replay = pt(saved(path, *CONFIGS[0]) / "replay.pt").to("cuda")
        stop = next(i for i, timestep in enumerate(replay.steps) if timestep.output) + 1
        prefix = replace(replay, maxy=0.2, steps=replay.steps[:stop])
        f, s, timing = base.forward(
            run.r, n, run.bk, *CONFIGS[0], run.obj, replay=prefix, gradient=True, maxy=0.2
        )
        assert torch.equal(data["NrY"][:2], f.N.detach().cpu())
        if not torch.equal(s[1].detach().cpu(), data["spectrum"][1]):
            s = run.obj.spectra(torch.cat((f.N, data["NrY"][2:].cuda())))
        assert torch.equal(s[1].detach().cpu(), data["spectrum"][1])
        event("edge_prefix", path=rel(path), **timing)
    slope = base.strict_slope_residuals(s, run.obj)[1]
    records = []
    for j in sorted(ids):
        name = f"edge_{j}"
        run.vjp(path, n, f, s, name, slope[j], 1)
        records.append(
            dict(index=j, k=float(run.k[j]), residual=float(slope[j].detach()), name=name)
        )
    result = dict(
        centers=centers,
        peaks=peaks,
        starts=starts,
        ends=ends,
        edges=records,
        seconds=time.perf_counter() - t,
    )
    atomic_json(out / "edges.json", result)
    return result
