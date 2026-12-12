"""Decompose fixed-replay FD residuals through BK, the spectrum, and the focused loss."""

import numpy as np
import torch
from analyze_radial_restoration import write_csv
from multi_rapidity import terms
from physical_amplitude import CONFIGS, ROOT, H, P, atomic_json, read, saved
from verify_multi_rapidity import cpu_objective

OUT = P / "diagnostics/directions"


def split(f):
    d = f.parent
    a = read(f)
    name = d.parents[1].name
    record = read(P / "branches" / name / "accepted" / (d.name + ".json"))
    parent = ROOT / record["parent"]
    folder = saved(parent, *CONFIGS[0])
    k = torch.from_numpy(np.load(folder / "formal_spectra.npz")["k"])
    obj = cpu_objective(k, read(H / "input_provenance.json")["formal_config"])
    vjp = np.load(parent / "gradients/joint.npz")
    data = np.load(folder / "state.npz")
    left, right = [np.load(d / (x + ".npz")) for x in ("minus", "plus")]
    eps = a["epsilon"]
    exact = a["joint_vjp"]

    def linear(key, field):
        change = left[field] - right[field]
        return float(np.sum(vjp[key] * change) / (2 * eps))

    states = linear("dN_direct", "NrY")
    fourier = linear("dS", "spectrum")
    per, total, _, res = terms(torch.from_numpy(data["spectrum"]), obj)
    assert abs(float(total) - record["loss"][0]) < 1e-14
    # Hold the base positive support, Top-32 and maximum indices in the
    # diagnostic ONLY. This is the quadratic continuation of those terms.
    j = per.argmax()
    maxima = res.argmax(1, keepdims=True)
    top = res.topk(32).indices
    support = res > 0
    values = []
    switched = []
    for perturbed in (left, right):
        _, _, _, r = terms(torch.from_numpy(perturbed["spectrum"]), obj)
        branch = r * support
        score = branch.gather(1, maxima).squeeze(1).square() + branch.gather(1, top).square().mean(
            1
        )
        values.append(float(score.sum() + score[j]))
        changes = []
        for i in torch.where(per > 0)[0].tolist():
            activated = ((r[i] > 0) ^ support[i]).nonzero().flatten()
            valid = top[i][r[i, top[i]] > 0]
            alternate = r[i].topk(32).indices
            changes.append(
                dict(
                    iy=i,
                    base=int(support[i].sum()),
                    perturbed=int((r[i] > 0).sum()),
                    switched_k=k[activated].tolist(),
                    newly_contributing_k=k[valid[~support[i, valid]]].tolist(),
                    changed_max=int(maxima[i, 0]) != int(r[i].argmax()),
                    changed_top_set=sorted(set(top[i].tolist()) ^ set(alternate.tolist())),
                )
            )
        switched.append(changes)
    fixed = (values[0] - values[1]) / (2 * eps)
    full = a["joint_replay_fd"]
    row = dict(
        branch=name,
        index=record["index"],
        epsilon=eps,
        analytic=exact,
        replay=full,
        relative_gap=a["relative_gap"],
        actual=a["joint_dynamic"],
        rho=record["rho"],
        state_contraction=states,
        spectrum_contraction=fourier,
        fixed_objective=fixed,
        objective_switch=full - fixed,
        fixed_relative_gap=abs(fixed - exact) / abs(exact),
    )
    atomic_json(d / "loss_support.json", dict(**row, changes=switched))
    return row


if __name__ == "__main__":
    torch.set_num_threads(1)
    write_csv(OUT / "summary.csv", [split(f) for f in sorted(OUT.glob("*/*/step_*/audit.json"))])
