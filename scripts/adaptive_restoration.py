"""Experimental FP64 adaptive continuation. Historical states are read-only."""

import argparse
import json
import time
import traceback
from dataclasses import replace
from pathlib import Path

import constrained_initial_state_optimization as base
import numpy as np
import torch
from constrained_initial_state_optimization import DEFAULT as H
from constrained_initial_state_optimization import atomic_json, digest
from verify_constrained_candidates import gamma_extrema_audit

ROOT = base.ROOT
R = ROOT / "results/adaptive_trust_region_restoration"
CONFIGS = [(100000, 7), (100000, 59), (500000, 7), (500000, 59)]
START = H / "update_02"


def read(path):
    return json.loads(Path(path).read_text())


def pt(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def rel(path):
    return str(Path(path).relative_to(ROOT))


def log(event, **items):
    data = dict(t=time.time(), event=event, **items)
    print(data, flush=True)
    with (R / "performance/events.jsonl").open("a") as f:
        f.write(json.dumps(data, allow_nan=False) + "\n")


def saved(folder, mc, seed):
    if folder.parent == H:
        return folder / (
            "trial_0.0001_1" if (mc, seed) == CONFIGS[0] else f"cross_mc{mc}_seed{seed}"
        )
    return folder / f"mc{mc}_seed{seed}"


def kkt(q, info, r, k, path, expected, gamma_log_r=None):
    """Multipliers for dimensionless u=p/R, constraints A u/||A|| <= b/(R||A||)."""
    calls = []
    A, b, radius, ids = [q[key] for key in ("A", "b", "radius", "indices")]
    radius = float(radius)
    p, _ = base.project_qp(q["direction"], A, b, radius, diagnostics=calls)
    np.testing.assert_array_equal(p, expected)
    mu, u, dual, indices = next(x for x in reversed(calls) if np.array_equal(x[1] * radius, p))
    norm = np.linalg.norm(A, axis=1)
    nz = norm != 0
    C = np.vstack([A[nz] / norm[nz, None], -np.eye(len(u)), np.eye(len(u))])
    bounds = np.r_[b[nz] / (norm[nz] * radius), np.ones(2 * len(u))]
    slack = bounds - C @ u
    stationarity = (1 + mu) * u - q["direction"] / radius + C.T @ dual
    names = list(info["constraint_family_sizes"])
    offsets = np.cumsum([0] + list(info["constraint_family_sizes"].values()))
    fields = np.exp(np.linspace(np.log(1e-5), np.log(1e3), 12001))
    if gamma_log_r is not None:
        fields = np.exp(gamma_log_r)
    rows = []
    for j in indices - 1:
        if j >= nz.sum():
            label = "box"
            idx = int((j - nz.sum()) % len(u))
            scale = 1.0
            loc = dict(variable=idx)
        else:
            index = ids[nz][j]
            group = np.searchsorted(offsets[1:], index, side="right")
            idx = int(index - offsets[group])
            label = names[group]
            scale = float(norm[nz][j])
            if label.startswith("Y0"):
                loc = {"k": float(k[idx])}
                if "strict" in label:
                    loc["k_end"] = float(k[idx + 1])
            elif label.startswith("gamma"):
                loc = {"r": float(fields[idx])}
            elif label.startswith("evolved_"):
                loc = dict(objective=label.removeprefix("evolved_"))
            elif label.startswith("small"):
                loc = {"r": 0.001}
            else:
                loc = {"r": float(r[idx]), "r_end": float(r[idx + 1])}
        rows.append(
            dict(
                family=label,
                index=idx,
                row_norm=scale,
                dual_scaled=float(dual[j]),
                dual_p=float(dual[j] * radius / scale),
                slack_scaled=float(slack[j]),
                **loc,
            )
        )
    normu = np.linalg.norm(u)
    out = dict(
        active=len(rows),
        working=len(A),
        trust_multiplier=mu,
        ratio=float(normu),
        L2=float(np.linalg.norm(p)),
        Linf=float(abs(p).max()),
        stationarity=float(abs(stationarity).max()),
        primal=float(max(0, -slack.min(), normu - 1)),
        dual=float(max(0, -dual.min(), -mu)),
        complementarity=float(max(abs(slack * dual).max(), abs(mu * (normu**2 - 1) / 2))),
        families={name: sum(z["family"] == name for z in rows) for name in names},
        definition=(
            "Final separated working QP only. u=p/R, C=A/row_norm, rhs=b/(R row_norm); "
            "dual_p=dual_scaled R/row_norm for original projection objective 0.5||p-raw||^2. "
            "L2 residual uses mu*(||u||^2-1)/2."
        ),
        bitwise_verified=True,
    )
    atomic_json(path / "kkt.json", dict(**out, rows=rows))
    np.savez_compressed(
        path / "multipliers.npz", row_norm=norm, nonzero=nz, dual_scaled=dual, slack_scaled=slack
    )
    return out


def linear_audit(model, geometry, p, info):
    """Compare every physical inequality with its stricter local projection target."""
    mask = model.active

    def qp_families(z):
        return tuple(geometry.families(base.amplitude_from_active(model, z), qp=True).values())

    residues, changes = torch.autograd.functional.jvp(qp_families, model.logits[mask].detach(), p)
    separation = {}
    for name, v, d in zip(info["constraint_family_sizes"], residues, changes):
        buffer = geometry.gamma_point_roundoff_inward if name == "gamma_nonincreasing" else 0.0
        local = d - torch.where(v <= 0, -0.5 * v, -2 * v)
        separation[name] = dict(
            conservative_target_residual=float(local.max()),
            formal_linear_residual=float((d + v - buffer).max()),
        )
    return separation


class Run:
    maxy = 2.0

    def __init__(self):
        self.r, self.original, self.k, self.bk, self.cfg, self.obj, self.model = base.setup(H)
        self.c = base.InitialConstraints(self.r, self.original, self.obj)
        self.rn = self.r.cpu().numpy()
        self.kn = self.k.cpu().numpy()
        self.restore(START)

    def restore(self, folder, *, event=log):
        self.parent = folder
        self.state = pt(folder / "accepted.pt")
        self.g = pt(folder / "after_gradients.pt")
        self.z = self.state["logits"].cuda()
        self.n = self.state["N0"].cuda()
        self.gn = self.g["gradient_N0"].cuda()
        self.gz = self.g["gradient_logits"].cuda()
        with torch.no_grad():
            self.model.logits.copy_(self.z)
        n = self.model()
        assert torch.equal(n, self.n) and torch.equal(self.g["N0"], self.state["N0"])
        gz = torch.autograd.grad(n, self.model.logits, self.gn)[0]
        torch.testing.assert_close(gz, self.gz, rtol=2e-14, atol=0)
        self.jac = torch.autograd.grad(self.model().sum(), self.model.logits)[0]
        self.audit = self.c.audit(self.n)
        assert self.audit["passed"] and gamma_extrema_audit(self.r, self.n)["passed"]
        self.priors = {}
        for mc, seed in CONFIGS:
            p = saved(folder, mc, seed)
            rec = read(p / "record.json")
            state = pt(p / "state.pt")
            replay = pt(p / "replay.pt")
            assert (
                replay.config == replace(self.bk, MCINTPOINTS=mc)
                and replay.maxy == 2
                and replay.seed == seed
                and replay.method == "adaptive"
            )
            assert torch.equal(replay.r, self.r.cpu()) and torch.equal(
                state["NrY"][0], self.n.cpu()
            )
            assert json.loads(json.dumps(replay.metadata())) == rec["replay"]
            if (mc, seed) == CONFIGS[0]:
                for key in ("N0", "NrY", "spectrum", "r", "y"):
                    assert torch.equal(state[key], self.state[key])
                assert (
                    base.restoration_loss(state["spectrum"].cuda(), self.obj).item()
                    == rec["metrics"]["focused"]
                    == self.g["record"]["loss"]
                )
            self.priors[mc, seed] = rec
        event(
            "restored",
            source=rel(folder),
            loss=self.g["record"]["loss"],
            gn=float(self.gn.norm()),
            gz=float(self.gz.norm()),
        )

    def history(self):
        final = pt(H / "final_initial.pt")
        assert torch.equal(final["final"], self.n.cpu()) and self.bk.C2 == final["C2"]
        history = read(H / "restoration.json")
        entries = []
        for i, it in enumerate(history["iterations"]):
            path = H / f"update_{i:02d}"
            out = R / "trust_region_scan" / f"history_{i + 1}"
            out.mkdir(exist_ok=True, parents=True)
            a = pt(path / "accepted.pt")
            g = pt(path / "after_gradients.pt")
            assert torch.equal(g["N0"], a["N0"]) and it["cross_validated"]
            assert np.array_equal(
                g["gradient_N0"].numpy(),
                np.load(path / "after_gradients_portable.npz")["gradient_N0"],
            )
            t = next(t for t in it["trials"] if t["accepted"])
            q = np.load(H / f"projection_repeats/update_{i:02d}.working_qp.npz")
            info = t["projection"]
            active = kkt(q, info, self.rn, self.kn, out, a["projected_direction"].numpy())
            entries.append(
                dict(
                    radius=info["radius"],
                    cosine=info["cosine"],
                    retention=info["projected_slope"] / info["unprojected_slope"],
                    predicted=t["predicted_decrease"],
                    actual=t["actual_decrease"],
                    rho=t["actual_decrease"] / t["predicted_decrease"],
                    **active,
                )
            )
        result = dict(
            experimental=True,
            source=rel(START),
            C2=self.bk.C2,
            history=entries,
            after_gradient=self.g["record"],
            input_checksums={
                rel(p): digest(p)
                for p in [
                    H / "restoration.json",
                    H / "input_provenance.json",
                    H / "final_initial.pt",
                    START / "accepted.pt",
                    START / "after_gradients.pt",
                ]
            },
            consistency=(
                "exact logits reconstruction, after-gradient chain rule, loss, NrY, spectra, "
                "steps, sampling configuration and epoch fingerprints verified"
            ),
            initial_constraints=self.audit,
        )
        atomic_json(R / "restored.json", result)
        return entries

    def proposal(self, path, radius, model=None, *, extra_log_r=(), tangents=None,
                 scale=None, event=log, gauss=None):
        model = self.model if model is None else model
        path.mkdir(parents=True, exist_ok=True)
        file = path / "proposal.json"
        if file.exists():
            rec = read(file)
            assert rec["parent"] == rel(self.parent) and rec["radius"] == radius
            return rec
        mask = model.active
        gradient = self.gz if scale is None else self.gz * scale
        rec = dict(parent=rel(self.parent), radius=radius, dimension=int(mask.sum()), passed=False)
        pre = path / "qp"
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        try:
            geometry = self.c
            if len(extra_log_r):
                np.save(path / "extra_log_r.npy", extra_log_r)
                rec["extra_log_r_count"] = len(extra_log_r)
                geometry = base.InitialConstraints(
                    self.r, self.original, self.obj, extra_log_r=extra_log_r
                )
            p, info = base.projected_direction(model, geometry, gradient, radius, pre, tangents=tangents)
        except RuntimeError as exc:
            rec.update(reason="QP", error=str(exc), seconds=time.perf_counter() - start)
            atomic_json(file, rec)
            event("qp_failed", path=rel(path), reason=str(exc))
            return rec
        torch.cuda.synchronize()
        rec["qp_s"] = time.perf_counter() - start

        rec["all_rows_linear"] = linear_audit(model, geometry, p, info)
        rec["peak_bytes"] = torch.cuda.max_memory_allocated()
        z = self.z.clone()
        physical_p = p if scale is None else p * scale[mask]
        z[mask] += physical_p
        with torch.no_grad():
            n = torch.func.functional_call(self.model, {"logits": z})
        assert torch.equal(n[~mask], self.n[~mask])
        dn = n - self.n
        raw = -radius * gradient[mask] / gradient[mask].norm()
        raw_logits = raw if scale is None else raw * scale[mask]
        fields = dict(
            r=self.r,
            N_before=self.n,
            N_after=n,
            logits_before=self.z,
            logits=z,
            gradient_N0=self.gn,
            gradient_logits=self.gz,
            jacobian=self.jac,
            mask=mask,
            raw=raw_logits,
            projected=physical_p,
        )
        if scale is not None:
            fields.update(scale=scale, raw_metric=raw, projected_metric=p)
        np.savez_compressed(
            path / "candidate.npz", **{key: v.detach().cpu().numpy() for key, v in fields.items()}
        )
        qp = Path(str(pre) + ".working_qp.npz")
        if not info["working_rows"]:
            np.savez_compressed(
                qp,
                A=np.zeros((0, len(raw))),
                b=np.empty(0),
                indices=np.array([], int),
                radius=radius,
                direction=raw.cpu().numpy(),
            )
        kk = kkt(
            np.load(qp),
            info,
            self.rn,
            self.kn,
            path,
            p.cpu().numpy(),
            geometry.gamma_x.cpu().numpy(),
        )
        start = time.perf_counter()
        safe, audit, errors = self.c.guards(n, self.audit, baseline_n=self.n)
        extrema = gamma_extrema_audit(self.r, n)
        rec.update(
            kkt=kk,
            cosine=info["cosine"],
            retention=info["projected_slope"] / info["unprojected_slope"],
            predicted=-info["projected_slope"],
            predicted_N=float(-self.gn @ dn),
            raw_prediction=-info["unprojected_slope"],
            delta_N_L2=float(dn.norm()),
            delta_N_Linf=float(dn.abs().max()),
            relative_L2=float((dn / self.n).norm()),
            relative_Linf=float((dn / self.n).abs().max()),
            audit=audit,
            errors=errors,
            extrema=extrema,
            audit_s=time.perf_counter() - start,
        )
        if (
            safe
            and audit["passed"]
            and extrema["passed"]
            and rec["predicted"] > 0
            and rec["predicted_N"] > 0
        ):
            ok, formal, arrays = base.formal_initial_guard(
                self.r, n, self.k, self.cfg, self.n, gauss=initial_gauss if gauss is None else gauss
            )
            rec["formal_initial"] = formal
            np.savez_compressed(path / "initial_gauss.npz", Gauss24=arrays[0], Gauss40=arrays[1])
            rec["passed"] = ok and all(x["violations"] == 0 for x in formal["gamma"].values())
        atomic_json(file, rec)
        event(
            "projection",
            path=rel(path),
            passed=rec["passed"],
            prediction=rec["predicted"],
            ratio=kk["ratio"],
            errors=errors,
        )
        return rec

    def scan(self):
        past = (
            read(R / "restored.json")["history"]
            if (R / "restored.json").exists()
            else self.history()
        )
        assert min(e["ratio"] for e in past) > 0.95
        for mult in (16, 8, 4, 2, 1):
            self.proposal(R / "trust_region_scan" / f"x{mult}", past[-1]["radius"] * mult)

    def evaluate(self, path, mc, seed, *, event=log):
        """Dynamic trajectory is checkpointed before the independent audit."""
        assert read(path / "proposal.json")["passed"]
        n = torch.from_numpy(np.load(path / "candidate.npz")["N_after"]).cuda()
        dest = saved(path, mc, seed)
        dest.mkdir(parents=True, exist_ok=True)
        event("evaluate", path=rel(dest))
        if (dest / "record.json").exists():
            state = pt(dest / "state.pt")
            plan = pt(dest / "replay.pt")
            assert (
                torch.equal(state["N0"], n.cpu())
                and plan.config == replace(self.bk, MCINTPOINTS=mc)
                and plan.seed == seed
                and plan.maxy == self.maxy
            )
            record = read(dest / "record.json")
            if "formal_metrics" in record:
                return record
            N, y, s = [state[x].cuda() for x in ("NrY", "y", "spectrum")]
        else:
            primary = (mc, seed) == CONFIGS[0] and "radial_ablation" not in path.parts and "metric" not in path.parts
            if primary:
                n = n.detach().requires_grad_(True)
            f, s, timing = base.forward(self.r, n, self.bk, mc, seed, self.obj, gradient=primary, maxy=self.maxy)
            if primary:
                self.graph = (path, n, f, s)
            n, s = n.detach(), s.detach()
            N, y = f.N.detach(), f.y
            base.save_flow(
                dest,
                n,
                f,
                s,
                dict(
                    samples=mc, seed=seed, metrics=base.violation_metrics(s, y, self.obj), **timing
                ),
            )
            record = read(dest / "record.json")
            event("forward_done", path=rel(dest), loss=record["metrics"]["focused"], **timing)
        assert bool(torch.isfinite(N).all() & torch.isfinite(s).all() & (N > 0).all())
        np.savez_compressed(
            dest / "state.npz",
            r=self.rn,
            N0=n.cpu().numpy(),
            NrY=N.cpu().numpy(),
            y=y.cpu().numpy(),
            spectrum=s.cpu().numpy(),
        )
        start = time.perf_counter()
        a, b = audited_gauss(dest, self.rn, N.cpu().log().numpy(), self.kn, y.cpu().numpy())
        formal = torch.from_numpy(b).cuda()
        record.update(
            formal_audit_s=time.perf_counter() - start,
            formal_metrics=base.violation_metrics(formal, y, self.obj),
            Gauss24_vs40_max_abs=float(np.max(abs(a - b))),
            Filon_vs_Gauss40_max_abs=float((s - formal).abs().max()),
            original_formal_scope=base.physical_audit(self.r, N, self.k, formal, y, self.cfg),
        )
        atomic_json(dest / "record.json", record)
        event("formal_done", path=rel(dest), seconds=record["formal_audit_s"])
        return record

    def validate(self, path, configs):
        file = path / "validation.json"
        rec = (
            read(file)
            if file.exists()
            else dict(parent=rel(self.parent), status="provisional", checks={})
        )
        assert rec["parent"] == rel(self.parent)
        trial = read(path / "proposal.json")
        assert trial["parent"] == rec["parent"] and trial["passed"]
        for mc, seed in configs:
            label = f"{mc}_{seed}"
            if label not in rec["checks"]:
                atomic_json(file, rec)
                after = self.evaluate(path, mc, seed)
                before = self.priors[mc, seed]
                a, b = before["metrics"], after["metrics"]
                ok = base.primary_improves(a, b)
                formal_ok = base.primary_improves(before["formal_metrics"], after["formal_metrics"])
                y0_ok = all(
                    after[key]["by_y"][0]["below_floor"]
                    == after[key]["by_y"][0]["strict_decrease_violations"]
                    == 0
                    for key in ["metrics", "formal_metrics"]
                )
                diff = a["focused"] - b["focused"]
                rho = diff / trial["predicted"] if (mc, seed) == CONFIGS[0] else None
                rec["checks"][label] = dict(
                    before=rel(saved(self.parent, mc, seed)),
                    after=rel(saved(path, mc, seed)),
                    passed=bool(ok and formal_ok and y0_ok and (rho is None or rho >= 0.5)),
                    filon=ok,
                    formal=formal_ok,
                    y0=y0_ok,
                    actual=diff,
                    rho=rho,
                    negatives=[a["negative_points"], b["negative_points"]],
                    minima=[a["worst"]["minimum"], b["worst"]["minimum"]],
                    losses=[a["focused"], b["focused"]],
                    local_worsening=local_worsening(a, b),
                )
                atomic_json(file, rec)
                log("check", path=rel(path), config=label, **rec["checks"][label])
            if not rec["checks"][label]["passed"]:
                rec["status"] = "rejected"
                break
        if len(rec["checks"]) == 4 and all(x["passed"] for x in rec["checks"].values()):
            rec["status"] = "cross_validated"
        atomic_json(file, rec)
        return rec


def local_worsening(a, b):
    out = []
    for old, new in zip(a["by_y"], b["by_y"]):
        worse = [
            k
            for k in (
                "negative_points",
                "below_floor",
                "maximum",
                "integral_logk",
                "rising_intervals",
                "strict_decrease_violations",
            )
            if new[k] > old[k]
        ]
        if min(0, new["minimum"]) < min(0, old["minimum"]):
            worse.append("negative_depth")
        if worse:
            out.append(dict(y=new["y"], fields=worse))
    return out


def audited_gauss(dest, r, logs, k, y):
    """Shard momentum only, retain the full radial panels by including kmax in each call."""
    from concurrent.futures import ThreadPoolExecutor

    file = dest / "formal_spectra.npz"
    if file.exists():
        with np.load(file) as a:
            assert np.array_equal(a["k"], k) and np.array_equal(a["y"], y)
            return a["Gauss24"], a["Gauss40"]
    gauss = base.formal_module("quadrature").gauss_spectra

    def block(kk):
        return gauss(r, logs, np.r_[kk, k[-1]], order=order)[:, :-1]

    results = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        for order in (24, 40):
            results.append(np.concatenate(list(pool.map(block, np.array_split(k, 10))), axis=1))
    np.savez_compressed(file, Gauss24=results[0], Gauss40=results[1], k=k, y=y)
    return results


def run_scan(run, wait=False):
    for m in [16, 8, 4, 2, 1]:
        path = R / "trust_region_scan" / f"x{m}"
        while wait and not (path / "proposal.json").exists():
            time.sleep(2)
        if read(path / "proposal.json")["passed"]:
            run.validate(path, CONFIGS[:1])


def initial_gauss(r, logs, k, order, *, root=R):
    import hashlib
    from concurrent.futures import ThreadPoolExecutor

    cache = root / "initial_gauss_cache"
    cache.mkdir(exist_ok=True)
    name = hashlib.sha256(r.tobytes() + logs.tobytes() + k.tobytes()).hexdigest()
    file = cache / f"{name}_{order}.npy"
    if file.exists():
        return np.load(file)
    gauss = base.formal_module("quadrature").gauss_spectra

    def block(kk):
        return gauss(r, logs, np.r_[kk, k[-1]], order=order)[:, :-1]

    with ThreadPoolExecutor(max_workers=12) as pool:
        out = np.concatenate(list(pool.map(block, np.array_split(k, 12))), axis=1)
    np.save(file, out)
    return out


def after_grad(run, path):
    """Retain accepted adjoint checkpoints or rebuild missing graph on exact replay."""
    if (path / "after_gradients.pt").exists():
        return
    primary = saved(path, *CONFIGS[0])
    state = pt(primary / "state.pt")
    record = read(primary / "record.json")
    q = np.load(path / "candidate.npz")
    graph = getattr(run, "graph", None)
    if graph and graph[0] == path:
        _, n, f, s = graph
        timing = dict(reused_dynamic_graph=True)
    else:
        n = state["N0"].cuda().requires_grad_()
        plan = pt(primary / "replay.pt").to("cuda")
        f, s, timing = base.forward(
            run.r, n, run.bk, *CONFIGS[0], run.obj, replay=plan, gradient=True
        )
        timing["reused_dynamic_graph"] = False
    assert torch.equal(f.N.detach().cpu(), state["NrY"]) and torch.equal(
        s.detach().cpu(), state["spectrum"]
    )
    loss = base.restoration_loss(s, run.obj)
    assert float(loss.detach()) == record["metrics"]["focused"]
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    gn = torch.autograd.grad(loss, n)[0]
    z = torch.from_numpy(q["logits"]).cuda().requires_grad_()
    value = torch.func.functional_call(run.model, {"logits": z})
    assert torch.equal(n.detach(), value.detach())
    gz = torch.autograd.grad(value, z, gn)[0]
    assert bool(torch.isfinite(gn).all() & torch.isfinite(gz).all())
    torch.cuda.synchronize()
    rec = dict(
        **timing,
        loss=float(loss.detach()),
        backward_s=time.perf_counter() - t,
        peak_bytes=torch.cuda.max_memory_allocated(),
        N0_norm=float(gn.norm()),
        logit_norm=float(gz.norm()),
        trajectory_bitwise_equal=True,
    )
    data = dict(N0=state["N0"], gradient_N0=gn.cpu(), gradient_logits=gz.cpu())
    np.savez_compressed(path / "after_gradients.npz", **{key: v.numpy() for key, v in data.items()})
    atomic_json(path / "after_gradients.json", rec)
    torch.save(dict(**data, record=rec), path / "after_gradients.pt")
    run.graph = None
    log("backward", path=rel(path), **rec)


def controller(radius, rho, ratio):
    if rho < 0.5:
        return radius / 2
    return radius * 2 if rho > 0.9 and ratio >= 0.95 else radius


def reject(path, reason):
    dest = R / "rejected_updates" / ("_".join(path.relative_to(R).parts) + ".json")
    atomic_json(dest, dict(path=rel(path), reason=reason))
    log("rejected", path=rel(path), reason=reason)


def accept(run, path, idx):
    v = read(path / "validation.json")
    assert v["status"] == "cross_validated" and set(v["checks"]) == {f"{m}_{s}" for m, s in CONFIGS}
    assert all(t["passed"] for t in v["checks"].values())
    q = np.load(path / "candidate.npz")
    proposal = read(path / "proposal.json")
    assert (
        proposal["passed"] and int(q["mask"].sum()) == 566 and "radial_ablation" not in path.parts
    )
    assert all(
        v["checks"][f"{m}_{s}"]["after"] == rel(saved(path, m, s))
        and v["checks"][f"{m}_{s}"]["before"] == rel(saved(run.parent, m, s))
        for m, s in CONFIGS
    )
    assert np.array_equal(run.n.cpu().numpy(), q["N_before"])
    after_grad(run, path)
    primary = saved(path, *CONFIGS[0])
    state = pt(primary / "state.pt")
    torch.save(
        dict(**state, logits=torch.from_numpy(q["logits"]), k=run.k.cpu()), path / "accepted.pt"
    )
    v0 = v["checks"]["100000_7"]
    nxt = controller(proposal["radius"], v0["rho"], proposal["kkt"]["ratio"])
    record = dict(
        index=idx,
        source=rel(path),
        parent=rel(run.parent),
        status="accepted",
        radius=proposal["radius"],
        next_radius=nxt,
        predicted=proposal["predicted"],
        predicted_N=proposal["predicted_N"],
        **v0,
    )
    atomic_json(R / "cross_validation" / f"step_{idx:02d}.json", v)
    atomic_json(R / "accepted_updates" / f"step_{idx:02d}.json", record)
    log("accepted", **record)
    run.restore(path)


def exchange_probes(idx):
    """Only prior full-grid failures may guide the next QP. Audit is unchanged."""
    if idx < 7:
        return ()
    peaks = []
    files = list((R / "trust_region_scan").glob("x*/proposal.json"))
    files.extend(
        f
        for f in (R / "proposals").glob("step_*/try_*/proposal.json")
        if int(f.parents[1].name.split("_")[1]) < idx
    )
    for path in files:
        peak = read(path).get("extrema", {})
        if peak and not peak["passed"]:
            peaks.append(np.log(peak["r_at_max"]))
    if not peaks:
        return ()
    # Sharply curved first two UV spline cells caused repeated failures between
    # the original probes. Include local offset points and the exact extrema.
    x = np.unique(
        np.r_[
            np.linspace(np.log(1e-5), np.log(1.25e-5), 1601),
            (np.array(peaks)[:, None] + np.linspace(-0.002, 0.002, 101)).flatten(),
        ]
    )
    return x[(x >= np.log(1e-5)) & (x <= np.log(1e3))]


def continuation(run, count=10):
    history = sorted((R / "accepted_updates").glob("step_*.json"))
    if history:
        run.restore(ROOT / read(history[-1])["source"])
    if not history:
        ranked = []
        for m in (16, 8, 4, 2, 1):
            p = R / "trust_region_scan" / f"x{m}"
            proposal = read(p / "proposal.json")
            if not proposal["passed"]:
                reject(p, "projection or initial constraints")
                continue
            v = run.validate(p, CONFIGS[:1])
            if v["status"] == "rejected":
                reject(p, "primary")
            else:
                ranked.append((v["checks"]["100000_7"]["actual"], p))
        for _, p in sorted(ranked, reverse=True):
            if run.validate(p, CONFIGS)["status"] == "cross_validated":
                accept(run, p, 4)
                break
            reject(p, "cross validation")
    while True:
        history = sorted((R / "accepted_updates").glob("step_*.json"))
        if run.priors[CONFIGS[0]]["metrics"]["maximum"] == 0:
            return "positivity_restored"
        if len(history) >= count:
            return "requested_updates_completed"
        idx = len(history) + 4
        radius = read(history[-1])["next_radius"] if history else 0.00005
        for attempt in range(9):
            path = R / "proposals" / f"step_{idx:02d}" / f"try_{attempt:02d}"
            trial = run.proposal(path, radius, extra_log_r=exchange_probes(idx))
            if trial["passed"]:
                val = run.validate(path, CONFIGS)
                if val["status"] == "cross_validated":
                    accept(run, path, idx)
                    break
                reject(path, "dynamic or cross validation")
                run.graph = None
            else:
                reject(path, "projection or initial constraints")
            radius /= 2
        else:
            return "no_certified_step_within_nine_resolves"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=10)
    args = parser.parse_args()
    for sub in [
        "performance",
        "trust_region_scan",
        "accepted_updates",
        "rejected_updates",
        "cross_validation",
        "radial_attribution",
        "radial_ablation",
        "bk_response",
        "kernel_decomposition",
        "fourier_response",
        "long_rapidity_validation",
    ]:
        (R / sub).mkdir(parents=True, exist_ok=True)
    begin = time.time()
    log("start", requested=args.updates)
    try:
        run = Run()
        if not (R / "restored.json").exists():
            run.history()
        if not list((R / "accepted_updates").glob("step_*.json")):
            run.scan()
            run_scan(run)
        status = continuation(run, args.updates)
        log("finished", status=status, wall_s=time.time() - begin)
    except BaseException:
        log("interrupted", error=traceback.format_exc(), wall_s=time.time() - begin)
        raise
