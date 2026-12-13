"""Run the public spectral refiner on archived step 41 or a full-grid tensor file."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from physical_amplitude import H, base, pt, read
from refiner_archive import SOURCE, Q, seal

from nlo_torch.spectral_refiner import RefinerConfig, SpectralRefiner, load_initial_state

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path)
    p.add_argument("--output", type=Path, default=Q / "positivity")
    p.add_argument(
        "--objective", choices=["auto", "positivity", "strict", "smoothness"], default="positivity"
    )
    p.add_argument("--maxy", type=float, default=3.0)
    p.add_argument("--updates", type=int, default=3)
    p.add_argument("--resume41", action="store_true")
    p.add_argument("--c2", type=float)
    p.add_argument("--physics", type=Path)
    p.add_argument("--momentum-grid", type=Path)
    p.add_argument("--smooth-certificate", type=Path)
    p.add_argument("--strict-certificate", type=Path)
    p.add_argument("--provenance", type=Path)
    args = p.parse_args()
    seal()
    r, n, k, bk, c, obj, model = base.setup(H)
    if args.resume41:
        n = pt(SOURCE / "accepted.pt")["N0"].cuda()
    elif args.input:
        if args.momentum_grid:
            first = args.momentum_grid.read_text().splitlines()[0]
            delimiter = "," if "," in first else None
            try:
                momenta = np.loadtxt(args.momentum_grid, delimiter=delimiter)
            except ValueError:
                momenta = np.loadtxt(args.momentum_grid, delimiter=delimiter, skiprows=1)
            if momenta.ndim == 2:
                momenta = momenta[:, 0]
            k = torch.as_tensor(momenta, dtype=torch.float64, device=r.device)
        d = load_initial_state(args.input, r=r, k=k)
        r, n, k = d["r"], d["N0"], d["k"]
        if "C2" not in d and args.c2 is None:
            raise ValueError("A new input requires C2 in its checkpoint or explicit --c2")
        bk = replace(bk, C2=float(d.get("C2", bk.C2)))
    else:
        raise ValueError("Supply --resume41 or a real input")
    if args.c2 is not None:
        bk = replace(bk, C2=args.c2)
    if args.physics:
        c = read(args.physics)
        c = c.get("formal_config", c)
    conf = RefinerConfig(
        output=args.output,
        physics=c,
        bk=bk,
        maxy=args.maxy,
        objective=args.objective,
        updates=args.updates,
        provenance=read(args.provenance) if args.provenance else {},
    )
    for name, file in (("smooth", args.smooth_certificate), ("strict", args.strict_certificate)):
        if file is None:
            continue
        with np.load(file) as evidence:
            if "k" in evidence and not np.array_equal(evidence["k"], k.cpu()):
                raise ValueError("Certificate momentum grid differs from the input")
            if evidence["support"].dtype != np.bool_:
                raise ValueError("Certificate support must be boolean")
            support = torch.from_numpy(evidence["support"]).to(r.device)
            if name == "smooth":
                if evidence["error"].dtype != np.float64:
                    raise ValueError("Smoothness errors must be FP64")
                conf.smooth_certificate = dict(
                    support=support, error=torch.from_numpy(evidence["error"]).to(r.device)
                )
            else:
                conf.strict_certificate = support
    plan = obj.plan if torch.equal(obj.plan.r, r[:-1]) and torch.equal(obj.plan.k, k) else None
    result = SpectralRefiner(r, k, conf, plan=plan).refine(
        n, resume=SOURCE if args.resume41 else None
    )
    print(
        "FINAL",
        result.status,
        len([x for x in result.history if x["status"] == "accepted"]),
        flush=True,
    )
