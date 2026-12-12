"""Sparse Y=0.2 flank guards with the exact accepted RK prefix."""

import time
from dataclasses import replace

import torch
from physical_amplitude import (
    CONFIGS,
    START,
    Trial,
    atomic_json,
    base,
    log,
    pt,
    read,
    rel,
    saved,
    spectrum,
)


def flanks(run, path):
    dest = run.gradient_path(path)
    cache = dest / "gradients/flanks.json"
    if cache.exists():
        return read(cache)
    t = time.perf_counter()
    values = torch.stack(
        [torch.from_numpy(spectrum(path, m, seed, "Filon")[1]) for m, seed in CONFIGS]
    ).cuda()
    current = base.strict_slope_residuals(values, run.obj)
    worst = current.max(0).values
    # Include the weakest seed's peak, two flanks and the active primary
    # interval separately. The first miss was 17 nodes left of that peak.
    peak = int(worst.argmax())
    active = torch.where(worst >= worst.max() - 0.035)[0]
    indices = {peak}
    for sign in (-1, 1):
        for gap in (17, 34):
            j = peak + sign * gap
            if int(active[0]) <= j <= int(active[-1]):
                indices.add(j)
    indices.discard(int(current[0].argmax()))
    if run.graph and run.graph[0] == path:
        _, n, f, s = run.graph
    else:
        data = pt(saved(path, *CONFIGS[0]) / "state.pt")
        n = run.n.clone().requires_grad_()
        replay = pt(saved(path, *CONFIGS[0]) / "replay.pt").to("cuda")
        stop = next(i for i, step in enumerate(replay.steps) if step.output) + 1
        plan = replace(replay, maxy=0.2, steps=replay.steps[:stop])
        f, s, timing = base.forward(
            run.r, n, run.bk, *CONFIGS[0], run.obj, replay=plan, gradient=True, maxy=0.2
        )
        assert torch.equal(data["NrY"][:2], f.N.detach().cpu())
        if not torch.equal(s[1].detach().cpu(), data["spectrum"][1]):
            s = run.obj.spectra(torch.cat((f.N, data["NrY"][2:].cuda())))
        log("early_prefix", path=rel(path), **timing)
    assert torch.equal(values[0], s[1].detach())
    sl = base.strict_slope_residuals(s, run.obj)[1]
    rows = []
    for j in sorted(indices):
        key = f"flank_{j}"
        run.vjp(dest, n, f, s, key, sl[j], 1)
        rows.append(
            dict(
                name=key,
                j=j,
                k=float(run.k[j]),
                worst=float(worst[j]),
                residuals=current[:, j].tolist(),
            )
        )
    result = dict(
        peak=peak, primary=int(current[0].argmax()), rows=rows, seconds=time.perf_counter() - t
    )
    atomic_json(cache, result)
    return result


if __name__ == "__main__":
    run = Trial()
    log("flanks", **flanks(run, START))
