"""EXPERIMENTAL high-budget restoration with full-grid constraint projection.

Existing CUDA VJPs, RK2 adjoints, Filon and production kernels are unchanged.
Only active initial constraints need VJPs; BK backwards are objective VJPs.
"""

import argparse
import importlib.util
import json
import math
import time
import traceback
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from direct_initial_state_optimization import (
    FullGridLogits,
    SpectralObjective,
    atomic_json,
    digest,
    formal_module,
    load_input,
    physical_audit,
    save_flow,
)
from scipy.interpolate import make_interp_spline

from nlo_torch.bk.differentiable import solve_bk_differentiable

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT / "results/experimental_gradient_optimization"
DEFAULT = ROOT / "results/constrained_gradient_optimization"


def policy():
    spec = importlib.util.spec_from_file_location(
        "pinned_restoration_policy", PREVIOUS / "formal_sources/spectral_policy.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


POLICY = policy()


def setup(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(4)
    if not (output / "physical_input.pt").exists():
        load_input(PREVIOUS, output)
    data = torch.load(output / "physical_input.pt", weights_only=False)
    provenance = json.loads((output / "input_provenance.json").read_text())
    assert digest(output / "physical_initial.csv") == provenance["physical_csv_sha256"], (
        "Initial CSV checksum mismatch"
    )
    assert digest(output / "formal_momentum_grid.csv") == provenance["momentum_csv_sha256"], (
        "Momentum CSV checksum mismatch"
    )
    native = np.loadtxt(output / "physical_initial.csv", delimiter=",", skiprows=1)
    assert np.array_equal(data["r"].numpy(), native[:, 0]) and np.array_equal(
        data["N0"].numpy(), native[:, 1]
    ), "Cached initial differs from original input"
    assert np.array_equal(
        data["k"].numpy(),
        np.loadtxt(output / "formal_momentum_grid.csv", delimiter=",", skiprows=1),
    ), "Cached momentum grid differs from original input"
    r, n, k = (data[key].cuda() for key in ("r", "N0", "k"))
    # Read-only reuse of the exact previous Filon geometry and formal taper.
    objective = SpectralObjective(
        r,
        k,
        provenance["formal_config"],
        PREVIOUS if (PREVIOUS / "filon_plan.pt").exists() else output,
    )
    source = provenance["source_config"]["bk_settings"]
    from dataclasses import fields

    from nlo_torch.bk.config import BKConfig

    base = BKConfig()
    kw = {}
    for field in fields(base):
        v = source[field.name]
        old = getattr(base, field.name)
        if hasattr(old, "name"):
            v = type(old)[v.rsplit(".", 1)[-1]]
        if isinstance(old, tuple):
            v = tuple(v)
        kw[field.name] = v
    bk = BKConfig(**kw)
    config = provenance["formal_config"]
    assert bk.C2 == 0.77971565338098747 and len(r) == 571 and len(k) == 8002
    model = FullGridLogits(n)
    assert int(model.active.sum()) == 566 and torch.equal(model(), n)
    return r, n, k, bk, config, objective, model


def negative_residuals(s, objective):
    return (objective.config["constraints"]["positive_floor"] - s) / objective.scale


def restoration_loss(s, objective):
    residual = negative_residuals(s, objective)
    return POLICY.focused_penalty(
        {str(i): row for i, row in enumerate(residual)}, topk=32, margin=0.0
    )


def strict_slope_residuals(s, objective):
    return (
        s.diff(dim=-1) / (objective.k.log().diff() * objective.slope_scale)
        + objective.config["constraints"]["monotonicity_margin"]
    )


def worst_interval(s, y, k, floor):
    flat = int(s.argmin())
    iy, ik = divmod(flat, s.shape[-1])
    left = right = ik
    while left > 0 and float(s[iy, left - 1]) < floor:
        left -= 1
    while right + 1 < len(k) and float(s[iy, right + 1]) < floor:
        right += 1
    return dict(
        y=float(y[iy]),
        iy=iy,
        left=left,
        right=right,
        k_low=float(k[left]),
        k_high=float(k[right]),
        minimum=float(s[iy, ik]),
        k_at_minimum=float(k[ik]),
    )


def violation_metrics(s, y, objective):
    r = negative_residuals(s, objective).relu()
    slopes = strict_slope_residuals(s, objective)
    rows = []
    for i, yy in enumerate(y.tolist()):
        top = r[i].topk(min(32, r.shape[-1])).values
        rows.append(
            dict(
                y=yy,
                minimum=float(s[i].min()),
                k_at_minimum=float(objective.k[s[i].argmin()]),
                negative_points=int((s[i] < 0).sum()),
                below_floor=int((r[i] > 0).sum()),
                maximum=float(r[i].max()),
                topk_mean=float(top.mean()),
                topk_square_mean=float(top.square().mean()),
                integral_logk=float(torch.trapezoid(r[i], objective.k.log())),
                rising_intervals=int((s[i].diff() > 0).sum()),
                strict_decrease_violations=int((slopes[i] > 0).sum()),
            )
        )
    worst = worst_interval(s, y, objective.k, objective.config["constraints"]["positive_floor"])
    return dict(
        focused=float(restoration_loss(s, objective)),
        maximum=float(r.max()),
        topk_square_sum=sum(x["topk_square_mean"] for x in rows),
        integral_logk=sum(x["integral_logk"] for x in rows),
        negative_points=sum(x["negative_points"] for x in rows),
        below_floor=sum(x["below_floor"] for x in rows),
        worst=worst,
        by_y=rows,
    )


def forward(r, n, bk, samples, seed, objective, replay=None, gradient=False, *, maxy=2.0):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.set_grad_enabled(gradient):
        f = solve_bk_differentiable(
            r, n, replace(bk, MCINTPOINTS=samples), maxy, seed, method="adaptive", replay=replay
        )
        s = objective.spectra(f.N)
    torch.cuda.synchronize()
    return (
        f,
        s,
        dict(
            forward_s=time.perf_counter() - start,
            forward_peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )


def baseline_folder(samples):
    return PREVIOUS / (
        "update_00/before" if samples == 2048 else f"cross_mc{samples}_seed7_initial"
    )


def analyze_budget(output, samples):
    r, n0, k, bk, config, obj, model = setup(output)
    folder = Path(output) / f"analysis_mc{samples}"
    folder.mkdir(exist_ok=True)
    archive = baseline_folder(samples)
    plan = (
        torch.load(archive / "replay.pt", weights_only=False).to("cuda")
        if (archive / "replay.pt").exists()
        else None
    )
    n = model()
    f, s, timing = forward(r, n, bk, samples, 7, obj, replay=plan, gradient=True)
    if plan is not None:
        baseline = torch.load(archive / "state.pt", weights_only=False)
        assert torch.equal(f.N.detach().cpu(), baseline["NrY"]), (
            "Archived original-initial replay mismatch"
        )
    save_flow(folder / "baseline", n, f, s, timing)
    metrics = violation_metrics(s.detach(), f.y, obj)
    region_path = Path(output) / "reference_worst_interval.json"
    if samples == 100000:
        atomic_json(region_path, metrics["worst"])
    region = json.loads(region_path.read_text()) if region_path.exists() else metrics["worst"]
    residual = negative_residuals(s, obj)
    direct_s = obj.spectra(n[None, :])
    mono = strict_slope_residuals(direct_s, obj)[0]
    iy = int((f.y - region["y"]).abs().argmin())
    left, right = region["left"], region["right"]
    components = {
        "positive_all_y": restoration_loss(s, obj),
        "positive_y2": POLICY.focused_penalty({"Y2": residual[-1]}, 32),
        "positive_worst_interval": POLICY.focused_penalty(
            {"region": residual[iy, left : right + 1]}, 32
        ),
        "initial_strict_decrease_violation": POLICY.focused_penalty({"Y0": mono}, 32),
        "initial_nearest_strict_constraint": mono.max(),
        "evolved_strict_decrease": POLICY.focused_penalty(
            {str(i): v for i, v in enumerate(strict_slope_residuals(s[1:], obj))}, 32
        ),
    }
    gradients = {}
    record = dict(
        experimental=True,
        samples=samples,
        seed=7,
        metrics=metrics,
        components={},
        timing=timing,
        replay_trajectory_bitwise_equal=True if plan is not None else None,
        reference_interval=region,
        training_allowed_for_positivity=metrics["maximum"] > 0,
        scope="Real FP64 forward and component VJPs on archived exact original-initial sampling/accepted stages",
    )
    for name, loss in components.items():
        start = time.perf_counter()
        zero = bool(loss.detach() == 0) and name != "initial_nearest_strict_constraint"
        if zero:
            gn, gz = torch.zeros_like(n), torch.zeros_like(model.logits)
        else:
            gn, gz = torch.autograd.grad(loss, (n, model.logits), retain_graph=True)
        torch.cuda.synchronize()
        assert gn.dtype == gz.dtype == torch.float64 and bool(
            torch.isfinite(gn).all() & torch.isfinite(gz).all()
        )
        gradients[name] = dict(N0=gn.detach().cpu(), logits=gz.detach().cpu())
        record["components"][name] = dict(
            value=float(loss.detach()),
            N0_norm=float(gn.norm()),
            logits_norm=float(gz[model.active].norm()),
            backward_s=time.perf_counter() - start,
            exact_zero_gradient=zero,
            peak_bytes=torch.cuda.max_memory_allocated(),
        )
        torch.save(
            dict(
                r=r.cpu(),
                N0=n0.cpu(),
                k=k.cpu(),
                y=f.y.cpu(),
                NrY=f.N.detach().cpu(),
                spectrum=s.detach().cpu(),
                active=model.active.cpu(),
                gradients=gradients,
            ),
            folder / "gradients.pt",
        )
        atomic_json(folder / "analysis.json", record)
        print("component", samples, name, record["components"][name], flush=True)
    atomic_json(folder / "analysis.json", record)
    return record


class InitialConstraints:
    """Original inequalities on a full-grid log-N quintic, with no NN certificate.

    Gamma is 0.5*d(log N)/d(log r). Cap/nonnegative tolerances and the small-r
    probe are the original formal ones. The original neural gamma-nonincreasing
    certificate is restored at its original tolerance for the free samples.
    """

    def __init__(self, r, n0, objective, *, extra_log_r=()):
        self.r, self.reference, self.obj = r, n0, objective
        self.config = objective.config
        x = np.log(r.cpu().numpy())
        identity = np.eye(len(x), dtype=np.float64)
        spline = make_interp_spline(x, identity, k=5, axis=0)
        points = np.linspace(np.log(1e-5), np.log(1e3), 12001)
        if len(extra_log_r):
            points = np.unique(np.r_[points, extra_log_r])
        second_spline = spline.derivative(2)
        count = len(second_spline.t) - second_spline.k - 1
        self.gamma_certificate = r.new_tensor(0.5 * second_spline.c[:count])
        greville = np.array(
            [second_spline.t[i + 1 : i + 1 + second_spline.k].mean() for i in range(count)]
        )
        self.cert_pivot = torch.as_tensor(
            np.clip(np.searchsorted(x, greville, side="right") - 1, 0, len(x) - 2), device=r.device
        )
        self.gamma_map = r.new_tensor(0.5 * spline(points, 1))
        self.gamma_slope_map = r.new_tensor(0.5 * spline(points, 2))
        self.small_map = r.new_tensor(
            0.5 * spline(math.log(self.config["physics"]["small_r_max"]), 1)
        )
        pivot = np.clip(np.searchsorted(x, points, side="right") - 1, 0, len(x) - 2)
        self.pivot = torch.as_tensor(pivot, device=r.device)
        self.x = r.new_tensor(x)
        self.dx = r.new_tensor(np.diff(x))
        self.gamma_x = r.new_tensor(points)
        self.small_pivot = int(
            np.clip(
                np.searchsorted(x, math.log(self.config["physics"]["small_r_max"])) - 1,
                0,
                len(x) - 2,
            )
        )
        self.geometry_version = "centered_identity_quintic_v1"
        self.use_certificate = False
        ell = n0.log()
        ulp = (torch.nextafter(ell, torch.full_like(ell, float("inf"))) - ell).abs()
        self.gamma_roundoff_inward = 64 * (self.gamma_certificate.abs() @ ulp)
        self.gamma_point_roundoff_inward = 64 * (self.gamma_slope_map.abs() @ ulp)
        self.fixed = (n0 == 0) | (n0 == 1)
        self.fixed[0] = True
        self.boundary_indices = [
            int(torch.argmin(abs(objective.k - v))) for v in (0.1, 1.0, 10.0, 20.0)
        ]

    def gamma_fields(self, n, need_prime=True):
        logs = n.log()
        local = logs[self.pivot]
        centred = logs[None, :] - local[:, None]
        gamma = (self.gamma_map * centred).sum(-1)
        affine_slope = (logs[self.pivot + 1] - local) / self.dx[self.pivot]
        affine = self.x[None, :] - self.x[self.pivot, None]
        gamma_prime = (
            (self.gamma_slope_map * (centred - affine_slope[:, None] * affine)).sum(-1)
            if need_prime
            else None
        )
        small = self.small_map @ (logs - logs[self.small_pivot])
        return gamma, gamma_prime, small

    def families(self, n, qp=False):
        s = self.obj.spectra(n[None, :])[0]
        gamma, gamma_prime, small = self.gamma_fields(
            n, need_prime=not (qp and self.use_certificate)
        )
        if qp and self.use_certificate:
            # Derivative B-spline basis is nonnegative and sums to one. Bounding
            # all its coefficients is a conservative sufficient certificate;
            # the original 12001 pointwise inequalities remain the final audit.
            ell = n.log()
            local = ell[self.cert_pivot]
            slope = (ell[self.cert_pivot + 1] - local) / self.dx[self.cert_pivot]
            centred = (
                ell[None, :]
                - local[:, None]
                - slope[:, None] * (self.x[None, :] - self.x[self.cert_pivot, None])
            )
            gamma_prime = (self.gamma_certificate * centred).sum(-1) + self.gamma_roundoff_inward
        if qp and not self.use_certificate:
            gamma_prime = gamma_prime + self.gamma_point_roundoff_inward
        values = dict(
            Y0_positive=(self.config["constraints"]["positive_floor"] - s) / self.obj.scale,
            Y0_strict_decrease=strict_slope_residuals(s[None, :], self.obj)[0],
            initial_N_nondecreasing=n[:-1] - n[1:],
            gamma_lower=-gamma - 1e-12,
            gamma_cap=gamma - self.config["physics"]["gamma_max"] - 1e-12,
            gamma_nonincreasing=gamma_prime - 1e-12,
            small_r_gamma=(self.config["physics"]["small_r_gamma_min"] - small).reshape(1),
        )
        return values

    def audit(self, n, spectrum=None):
        with torch.no_grad():
            values = self.families(n)
            gamma, slope, small = self.gamma_fields(n)
            groups = {
                name: dict(
                    maximum=float(v.max()),
                    violations=int((v > 0).sum()),
                    focused=float(POLICY.focused_penalty({name: v}, 32)),
                )
                for name, v in values.items()
            }
            return dict(
                passed=all(v["violations"] == 0 for v in groups.values())
                and torch.equal(n[self.fixed], self.reference[self.fixed])
                and bool(((n >= 0) & (n <= 1)).all()),
                families=groups,
                fixed_boundary_equal=torch.equal(n[self.fixed], self.reference[self.fixed]),
                N_range=[float(n.min()), float(n.max())],
                gamma_min=float(gamma.min()),
                gamma_max=float(gamma.max()),
                small_r_gamma=float(small),
                gamma_nonincreasing_original_structural_audit=dict(
                    maximum_dgamma_dlogr=float(slope.max()),
                    violations=int((slope > 1e-12).sum()),
                    enforcement="Included as a restoration inequality at the unchanged original 1e-12 threshold; finite-grid evaluation of the same derivative definition",
                ),
                adjacent_k_intervals=len(self.obj.k) - 1,
                all_band_junctions_checked=True,
                geometry_version=self.geometry_version,
            )

    def guards(self, n, baseline, baseline_n=None):
        now = self.audit(n)
        fail = []
        with torch.no_grad():
            previous_values = self.families(self.reference if baseline_n is None else baseline_n)
            candidate_values = self.families(n)
        for name, b in baseline["families"].items():
            c = now["families"][name]
            broken = (previous_values[name] <= 0) & (candidate_values[name] > 0)
            if bool(broken.any()):
                fail.append(
                    dict(
                        family=name,
                        reason="previously satisfied individual inequalities broken",
                        count=int(broken.sum()),
                        maximum_new_residual=float(candidate_values[name][broken].max()),
                    )
                )
            if b["violations"] == 0 and c["violations"] > 0:
                fail.append(
                    dict(
                        family=name,
                        reason="previously satisfied constraint broken",
                        before=b,
                        after=c,
                    )
                )
            elif b["violations"] > 0 and (
                c["maximum"] > b["maximum"] or c["focused"] >= b["focused"]
            ):
                fail.append(
                    dict(family=name, reason="infeasible family not restored", before=b, after=c)
                )
        if not now["fixed_boundary_equal"] or now["N_range"][0] < 0 or now["N_range"][1] > 1:
            fail.append(
                dict(family="physical_boundaries", reason="fixed node or unit interval changed")
            )
        return not fail, now, fail


def amplitude_from_active(model, z):
    full = torch.zeros_like(model.logits).index_copy(0, model.active.nonzero().flatten(), z)
    return torch.func.functional_call(model, {"logits": full})


def project_qp(d, A, b, radius, *, diagnostics=None):
    """Strictly convex full-566 QP, Goldfarb-Idnani active-set factorization."""
    import quadprog

    d = np.asarray(d, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64).reshape(-1, len(d))
    b = np.asarray(b, dtype=np.float64)
    lengths = np.linalg.norm(A, axis=1)
    zero = lengths == 0
    if np.any(zero & (b < 0)):
        raise RuntimeError("Infeasible zero-Jacobian constraint")
    A, b, lengths = A[~zero], b[~zero], lengths[~zero]
    if (np.maximum(-b, 0) / lengths).max(initial=0) > radius * (1 + 1e-12):
        raise RuntimeError(
            "Infeasible trust region: individual constraint lower bound exceeds radius"
        )
    AA = A / lengths[:, None]
    bound = b / (lengths * radius)
    size = len(d)
    C = np.concatenate((-AA.T, np.eye(size), -np.eye(size)), axis=1)
    rhs = np.r_[-bound, -np.ones(size), -np.ones(size)]
    q = d / radius
    calls = []

    def solve(multiplier):
        try:
            result = quadprog.solve_qp((1 + multiplier) * np.eye(size), q, C, rhs)
        except ValueError as exc:
            raise RuntimeError(
                "QP infeasible or dependent constraints unresolved: " + str(exc)
            ) from exc
        calls.append(
            dict(
                multiplier=multiplier,
                iterations=[int(v) for v in result[3]],
                active_rows=len(result[5]),
            )
        )
        if diagnostics is not None:
            diagnostics.append((multiplier, result[0], result[4], result[5]))
        return result[0]

    u = solve(0.0)
    if np.linalg.norm(u) > 1 + 1e-10:
        low, high = 0.0, 1.0
        for _ in range(45):
            trial = solve(high)
            if np.linalg.norm(trial) <= 1:
                u = trial
                break
            low, high = high, 2 * high
        else:
            raise RuntimeError("Infeasible L2 trust region")
        for _ in range(35):
            mid = (low + high) / 2
            trial = solve(mid)
            if np.linalg.norm(trial) > 1:
                low = mid
            else:
                high = mid
                u = trial
    p = radius * u
    error = np.maximum(A @ p - b, 0)
    normalized = float((error / lengths).max(initial=0))
    info = dict(
        success=True,
        solver="Goldfarb-Idnani",
        calls=calls,
        linear_max_violation=float(error.max(initial=0)),
        normalized_violation=normalized,
        trust_norm=float(np.linalg.norm(p)),
        dimension=size,
        active_rows=len(A),
    )
    if not np.isfinite(p).all() or normalized > 1e-9 or np.linalg.norm(p) > radius * (1 + 1e-9):
        raise RuntimeError("QP unresolved: " + json.dumps(info))
    return p, info


def projected_direction(model, constraints, gradient, radius, output, proposal_norm=None, *, tangents=None):
    start_time = time.perf_counter()
    z = model.logits[model.active].detach()
    g = gradient[model.active].detach()
    if not bool(torch.isfinite(g).all()) or float(g.norm()) == 0:
        raise RuntimeError(
            "No finite nonzero negative-spectrum gradient; no restoration descent direction can be asserted"
        )
    raw = -min(radius, proposal_norm if proposal_norm is not None else radius) * g / g.norm()

    def families(v):
        groups = constraints.families(amplitude_from_active(model, v), qp=True)
        # Optional sparse evolved VJPs in the current QP coordinates.
        # Each pair (row, bound) enforces row @ step <= bound.
        for key, (row, bound) in (tangents or {}).items():
            groups["evolved_"+key] = (row @ (v-z) - bound).reshape(1)
        return groups

    baseline = families(z)
    names = list(baseline)
    sizes = [baseline[n].numel() for n in names]
    offsets = np.cumsum([0] + sizes)
    values = torch.cat([baseline[n].flatten() for n in names]).detach()
    # Already feasible inequalities remain hard. Existing violations must improve
    # with reflection into the feasible interior. Half the existing feasible
    # slack is retained. These stricter local targets do not change formal thresholds.
    target = torch.where(values <= 0, -0.5 * values, -2.0 * values)
    if tangents:
        target[-len(tangents):] = z.new_tensor([b for _,b in tangents.values()])
    selected = set()
    rows = {}
    rounds = []

    def vec(v):
        return torch.cat([w.flatten() for w in families(v).values()])

    p = raw.clone()
    nonlinear_certificate = False
    original_n = amplitude_from_active(model, z).detach()
    original_audit = constraints.audit(original_n)
    for iteration in range(100):
        _, change = torch.autograd.functional.jvp(vec, z, p, create_graph=False)
        predicted = change - target
        if iteration > 0:
            candidate = amplitude_from_active(model, z + p).detach()
            safe, _, _ = constraints.guards(candidate, original_audit, baseline_n=original_n)
            if safe:
                nonlinear_certificate = True
                rounds.append(
                    dict(
                        round=iteration,
                        working_rows=len(selected),
                        unrelaxed_nonlinear_initial_guards_pass=True,
                    )
                )
                break
        add = []
        pred_cpu = predicted.detach().cpu().numpy()
        for name, start, stop in zip(names, offsets[:-1], offsets[1:]):
            part = pred_cpu[start:stop]
            if part.max(initial=-np.inf) <= 0:
                continue
            if name.startswith("gamma_") and len(part) == len(constraints.gamma_x):
                # One separating worst point per native spline interval avoids
                # repeatedly selecting adjacent samples of a single peak.
                bins = (
                    torch.searchsorted(constraints.x, constraints.gamma_x, right=True)
                    .clamp(1, len(constraints.x) - 1)
                    .cpu()
                    .numpy()
                )
                edges = np.r_[0, 1 + np.flatnonzero(np.diff(bins)), len(part)]
                for a, b in zip(edges[:-1], edges[1:]):
                    j = a + int(np.argmax(part[a:b]))
                    if part[j] > 0:
                        add.append(start + j)
            elif name.startswith("Y0_"):
                peaks = (
                    np.r_[True, part[1:] >= part[:-1]]
                    & np.r_[part[:-1] >= part[1:], True]
                    & (part > 0)
                )
                add.extend((start + np.flatnonzero(peaks)).tolist())
            else:
                add.extend((start + np.flatnonzero(part > 0)).tolist())
        if iteration == 0:
            if tangents:
                add.extend(range(len(values)-len(tangents),len(values)))
            # Nearest initial spectral constraints are near-active even before a
            # predicted crossing. No BK VJP is used for these Jacobian rows.
            for j in (0, 1):
                part = values[offsets[j] : offsets[j + 1]]
                add.extend((offsets[j] + part.topk(8).indices).tolist())
        group_error = {
            name: float(predicted[a:b].max())
            for name, a, b in zip(names, offsets[:-1], offsets[1:])
        }
        if iteration == 0:
            for a, b in zip(offsets[:-1], offsets[1:]):
                current = values[a:b]
                if float(current.max()) > 0:
                    add.extend((a + current.topk(min(16, len(current))).indices).tolist())
        new = sorted(set(idx for idx in add if idx not in selected))
        progress = dict(
            round=iteration,
            working_rows=len(selected),
            linearized_group_error=group_error,
            rounds=rounds,
        )
        atomic_json(Path(str(output) + ".progress.json"), progress)
        print("QP separation", iteration, len(selected), group_error, flush=True)
        if float(predicted.max()) <= 1e-12:
            rounds.append(
                dict(
                    round=iteration,
                    working_rows=len(selected),
                    linearized_all_rows_max=float(predicted.max()),
                )
            )
            break
        if not new:
            raise RuntimeError(
                "Working-set projection stalled with violating linearized constraints: "
                + str(float(predicted.max()))
            )
        leaf = z.detach().requires_grad_()
        residual_vector = vec(leaf)
        for start in range(0, len(new), 8):
            batch = new[start : start + 8]
            seeds = residual_vector.new_zeros((len(batch), len(residual_vector)))
            seeds[
                torch.arange(len(batch), device=z.device), torch.tensor(batch, device=z.device)
            ] = 1.0
            (jac,) = torch.autograd.grad(
                residual_vector, leaf, seeds, is_grads_batched=True, retain_graph=True
            )
            for idx, row in zip(batch, jac):
                rows[idx] = row.detach().cpu().numpy()
                selected.add(idx)
        ids = sorted(selected)
        A = np.stack([rows[idx] for idx in ids])
        b = target[ids].cpu().numpy()
        np.savez_compressed(
            Path(str(output) + ".working_qp.npz"),
            direction=raw.cpu().numpy(),
            A=A,
            b=b,
            radius=radius,
            indices=np.array(ids),
        )
        try:
            candidate, info = project_qp(raw.cpu().numpy(), A, b, radius)
        except Exception as exc:
            atomic_json(
                Path(str(output) + ".conflict.json"),
                dict(
                    radius=radius,
                    error=str(exc),
                    rows=[
                        dict(
                            index=int(idx),
                            family=names[int(np.searchsorted(offsets[1:], idx, side="right"))],
                            residual=float(values[idx]),
                            required_change=float(target[idx]),
                            jacobian_norm=float(np.linalg.norm(rows[idx])),
                        )
                        for idx in ids
                    ],
                ),
            )
            raise
        p = z.new_tensor(candidate)
        rounds.append(
            dict(
                round=iteration,
                working_rows=len(ids),
                QP=info,
                new_constraints=[
                    dict(
                        index=int(idx),
                        family=names[int(np.searchsorted(offsets[1:], idx, side="right"))],
                        residual=float(values[idx]),
                    )
                    for idx in new
                ],
            )
        )
    else:
        raise RuntimeError(
            "All-constraint linearized separation did not converge in 100 active-set rounds"
        )
    result = dict(
        radius=radius,
        seconds=time.perf_counter() - start_time,
        peak_bytes=torch.cuda.max_memory_allocated() if model.logits.is_cuda else None,
        unprojected_slope=float(g @ raw),
        projected_slope=float(g @ p),
        unrelaxed_nonlinear_initial_guards_pass=nonlinear_certificate,
        roundoff_inward_coefficient_max=float(constraints.gamma_roundoff_inward.max()),
        cosine=float(torch.dot(raw, p) / (raw.norm() * p.norm())) if float(p.norm()) else None,
        dimension=int(model.active.sum()),
        working_rows=len(selected),
        rounds=rounds,
        gamma_QP_certificate=(
            "Nonnegative derivative B-spline coefficient bound"
            if constraints.use_certificate
            else "Original 12001 pointwise derivative inequalities, with numerical inward buffer only in QP; final audit uses unchanged original thresholds"
        ),
        constraint_family_sizes=dict(zip(names, sizes)),
        initially_infeasible_families=[name for name in names if bool((baseline[name] > 0).any())],
        local_protection="retain half of feasible slack; reflect existing positive residuals inside by their own magnitude; final official thresholds unchanged",
    )
    torch.save(
        dict(
            raw=raw.cpu(),
            projected=p.cpu(),
            active=model.active.cpu(),
            logits=model.logits.detach().cpu(),
            gradient=gradient.cpu(),
        ),
        Path(str(output) + ".pt"),
    )
    atomic_json(Path(str(output) + ".json"), result)
    return p, result


def probe_projection(output, radius, proposal_norm=None):
    r, n0, k, bk, config, obj, model = setup(output)
    constraints = InitialConstraints(r, n0, obj)
    baseline = constraints.audit(n0)
    atomic_json(Path(output) / "initial_constraints.json", baseline)
    data = torch.load(Path(output) / "analysis_mc100000/gradients.pt", weights_only=False)
    gradient = data["gradients"]["positive_all_y"]["logits"].cuda()
    folder = Path(output) / "projection_probe_active_set"
    folder.mkdir(exist_ok=True)
    start = time.perf_counter()
    p, info = projected_direction(
        model,
        constraints,
        gradient,
        radius,
        folder / f"radius_{radius:g}",
        proposal_norm=proposal_norm,
    )
    old = model.logits.detach().clone()
    trials = []
    for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625):
        with torch.no_grad():
            model.logits[model.active] = old[model.active] + alpha * p
        candidate = model().detach()
        passed, audit, failures = constraints.guards(candidate, baseline)
        item = dict(
            alpha=alpha,
            initial_guard_pass=passed,
            audit=audit,
            failures=failures,
            predicted_decrease=float(-alpha * gradient[model.active] @ p),
            delta_N0_Linf=float((candidate - n0).abs().max()),
        )
        trials.append(item)
        atomic_json(
            folder / f"trials_{radius:g}.json",
            dict(projection=info, trials=trials, seconds=time.perf_counter() - start),
        )
        print(
            "probe",
            radius,
            alpha,
            passed,
            [(v["family"], v["reason"]) for v in failures],
            flush=True,
        )
        if passed:
            torch.save(
                dict(
                    logits=model.logits.detach().cpu(),
                    N0=candidate.cpu(),
                    projection=info,
                    alpha=alpha,
                ),
                folder / f"candidate_{radius:g}.pt",
            )
            break
    return trials


def primary_improves(before, after):
    return (
        after["focused"] < before["focused"]
        and after["maximum"] < before["maximum"]
        and after["worst"]["minimum"] > before["worst"]["minimum"]
        and after["integral_logk"] <= before["integral_logk"]
        and after["negative_points"] <= before["negative_points"]
    )


def formal_initial_guard(r, n, k, config, baseline_n, *, gauss=None):
    """Independent original Gauss24/40 and original gamma definition, no BK."""
    from scipy.interpolate import make_interp_spline

    arrays = []
    reports = []
    fail = []
    start = time.perf_counter()
    if gauss is None:
        gauss = formal_module("quadrature").gauss_spectra
    for value in (baseline_n, n):
        logs = np.log(value.detach().cpu().numpy())
        profile = []
        for order in (24, 40):
            profile.append(gauss(r.cpu().numpy(), logs[None, :], k.cpu().numpy(), order=order)[0])
        arrays.append(profile)
        spline = make_interp_spline(np.log(r.cpu().numpy()), logs, k=5)
        probe = np.linspace(np.log(1e-5), np.log(1e3), 12001)
        gamma = 0.5 * spline(probe, 1)
        prime = 0.5 * spline(probe, 2)
        reports.append(
            dict(
                gamma_lower=-gamma - 1e-12,
                gamma_cap=gamma - config["physics"]["gamma_max"] - 1e-12,
                gamma_nonincreasing=prime - 1e-12,
                small_r_gamma=np.atleast_1d(
                    config["physics"]["small_r_gamma_min"]
                    - 0.5 * spline(math.log(config["physics"]["small_r_max"]), 1)
                ),
            )
        )
    scale = (0.01 / (1 + (k.cpu().numpy() / 2) ** 2) ** 2).clip(min=1e-9)
    slope_scale = ((scale[:-1] + scale[1:]) * 0.5).clip(min=1e-8)
    for j, order in enumerate((24, 40)):
        old, new = arrays[0][j], arrays[1][j]
        families = dict(
            positive=(config["constraints"]["positive_floor"] - new) / scale,
            strict_decrease=np.diff(new) / (np.diff(np.log(k.cpu().numpy())) * slope_scale)
            + config["constraints"]["monotonicity_margin"],
        )
        previous = dict(
            positive=(config["constraints"]["positive_floor"] - old) / scale,
            strict_decrease=np.diff(old) / (np.diff(np.log(k.cpu().numpy())) * slope_scale)
            + config["constraints"]["monotonicity_margin"],
        )
        for name, value in families.items():
            if np.any((previous[name] <= 0) & (value > 0)):
                fail.append(
                    dict(
                        method="Gauss" + str(order),
                        family=name,
                        reason="previously satisfied point violated",
                        count=int(np.sum((previous[name] <= 0) & (value > 0))),
                    )
                )
    for name, old in reports[0].items():
        new = reports[1][name]
        if np.any((old <= 0) & (new > 0)):
            fail.append(
                dict(
                    method="independent gamma",
                    family=name,
                    reason="previously satisfied point violated",
                    count=int(np.sum((old <= 0) & (new > 0))),
                )
            )
        if old.max() > 0 and (
            new.max() > old.max() or np.maximum(new, 0).max() >= np.maximum(old, 0).max()
        ):
            fail.append(
                dict(
                    method="independent gamma",
                    family=name,
                    reason="existing violation not restored",
                    before=float(old.max()),
                    after=float(new.max()),
                )
            )
    return (
        not fail,
        dict(
            seconds=time.perf_counter() - start,
            failures=fail,
            initial_Gauss24_vs40=float(np.max(abs(arrays[1][0] - arrays[1][1]))),
            gamma={
                name: dict(maximum=float(v.max()), violations=int(np.sum(v > 0)))
                for name, v in reports[1].items()
            },
        ),
        arrays[1],
    )


def evaluate_and_save(folder, r, n, bk, samples, seed, obj, config):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "state.pt").exists() and (folder / "replay.pt").exists():
        cached = torch.load(folder / "state.pt", weights_only=False)
        assert torch.equal(cached["N0"], n.cpu()) and torch.equal(cached["r"], r.cpu()), (
            "Resume input mismatch"
        )
        replay = torch.load(folder / "replay.pt", weights_only=False).to("cuda")
        assert replay.config == replace(bk, MCINTPOINTS=samples) and replay.seed == seed, (
            "Resume configuration mismatch"
        )
        f = SimpleNamespace(r=r, y=cached["y"].cuda(), N=cached["NrY"].cuda(), replay=replay)
        s = cached["spectrum"].cuda()
        timing = (
            json.loads((folder / "forward_timing.json").read_text())
            if (folder / "forward_timing.json").exists()
            else dict(
                forward_s=None,
                forward_peak_bytes=None,
                missing_timing_reason="First run completed BK and saved state/replay, then failed on duplicate experimental keyword before writing timing; no fabricated measurement",
            )
        )
        timing["resumed_exact_saved_dynamic_forward"] = True
    else:
        f, s, timing = forward(r, n, bk, samples, seed, obj)
        atomic_json(folder / "forward_timing.json", timing)
        save_flow(folder, n, f, s, dict(stage="dynamic_forward_before_independent_audit", **timing))
    metrics = violation_metrics(s, f.y, obj)
    start = time.perf_counter()
    gauss = formal_module("quadrature").gauss_spectra
    assert bool((f.N > 0).all()) and bool(torch.isfinite(f.N).all()), (
        "Nonpositive or nonfinite BK amplitude in formal log-N audit"
    )
    logs = f.N.detach().cpu().log().numpy()
    a = gauss(r.cpu().numpy(), logs, obj.k.cpu().numpy(), order=24)
    b = gauss(r.cpu().numpy(), logs, obj.k.cpu().numpy(), order=40)
    formal_metrics = violation_metrics(torch.from_numpy(b).to(r.device), f.y, obj)
    record = dict(
        samples=samples,
        seed=seed,
        metrics=metrics,
        formal_metrics=formal_metrics,
        formal_audit_s=time.perf_counter() - start,
        Gauss24_vs40_max_abs=float(np.max(abs(a - b))),
        Filon_vs_Gauss40_max_abs=float((s - torch.from_numpy(b).to(s)).abs().max()),
        original_formal_scope=physical_audit(r, f.N, obj.k, torch.from_numpy(b).to(s), f.y, config),
        extended_scope="Strict decrease at every saved Y over all 8001 adjacent k intervals, including band junctions",
        **timing,
    )
    np.savez_compressed(
        folder / "formal_spectra.npz",
        k=obj.k.cpu().numpy(),
        y=f.y.cpu().numpy(),
        Gauss24=a,
        Gauss40=b,
    )
    save_flow(folder, n, f, s, record)
    return f, s, record


def restoration_experiment(output, updates=3, radii=(0.0001, 0.00003, 0.00001)):
    if (Path(output) / "restoration.json").exists():
        raise FileExistsError(
            "Restoration history already exists; use a new --output directory. Existing records are never overwritten."
        )
    output = Path(output)
    r, n0, k, bk, config, obj, model = setup(output)
    constraints = InitialConstraints(r, n0, obj)
    summary = dict(
        experimental=True,
        status="running",
        requested_updates=updates,
        accepted_updates=0,
        original_initial_start=True,
        C2=bk.C2,
        active_variables=int(model.active.sum()),
        iterations=[],
        limitations=[],
        uncompleted=[],
        primary="Full-rapidity normalized negative-spectrum maximum squared plus Top-32 positive square means",
        formal_thresholds=dict(
            positive_floor=config["constraints"]["positive_floor"],
            strict_margin=config["constraints"]["monotonicity_margin"],
            gamma_prime_upper=1e-12,
        ),
        historical_acceptance_gate_changed=False,
    )
    atomic_json(output / "restoration.json", summary)
    for iteration in range(updates):
        folder = output / f"update_{iteration:02d}"
        folder.mkdir(exist_ok=True)
        n = model()
        old_z = model.logits.detach().clone()
        before_n = n.detach().clone()
        baseline_audit = constraints.audit(before_n)
        atomic_json(folder / "initial_constraints_before.json", baseline_audit)
        if iteration == 0:
            data = torch.load(output / "analysis_mc100000/gradients.pt", weights_only=False)
            gn = data["gradients"]["positive_all_y"]["N0"].cuda()
            gz = data["gradients"]["positive_all_y"]["logits"].cuda()
            metrics = violation_metrics(data["spectrum"].cuda(), data["y"].cuda(), obj)
            torch.save(
                dict(
                    N0=before_n.cpu(),
                    gradient_N0=gn.cpu(),
                    gradient_logits=gz.cpu(),
                    NrY=data["NrY"],
                    spectrum=data["spectrum"],
                    r=r.cpu(),
                    y=data["y"],
                ),
                folder / "before.pt",
            )
        else:
            f, s, timing = forward(r, n, bk, 100000, 7, obj, gradient=True)
            loss = restoration_loss(s, obj)
            start = time.perf_counter()
            gn, gz = torch.autograd.grad(loss, (n, model.logits))
            torch.cuda.synchronize()
            metrics = violation_metrics(s.detach(), f.y, obj)
            save_flow(
                folder / "before",
                n,
                f,
                s,
                dict(
                    metrics=metrics,
                    backward_s=time.perf_counter() - start,
                    peak_bytes=torch.cuda.max_memory_allocated(),
                    **timing,
                ),
                gradient_N0=gn.detach().cpu(),
                gradient_logits=gz.detach().cpu(),
            )
        assert bool(torch.isfinite(gn).all() & torch.isfinite(gz).all())
        entry = dict(
            iteration=iteration,
            before=metrics,
            trials=[],
            initial_constraints_before=baseline_audit,
        )
        summary["iterations"].append(entry)
        atomic_json(output / "restoration.json", summary)
        if metrics["maximum"] == 0:
            entry["status"] = "no_negative_violation_no_positive_gradient_training"
            summary["status"] = "no_actual_negative_violation"
            summary["uncompleted"].append(
                "Actual trajectory has no negative-spectrum violation; no positivity descent update asserted"
            )
            break
        accepted = False
        for radius in radii:
            with torch.no_grad():
                model.logits.copy_(old_z)
            try:
                p, projection = projected_direction(
                    model, constraints, gz, radius, folder / f"projection_{radius:g}"
                )
            except Exception as exc:
                entry["trials"].append(
                    dict(radius=radius, stage="QP", accepted=False, error=str(exc))
                )
                atomic_json(output / "restoration.json", summary)
                continue
            if projection["projected_slope"] >= 0:
                entry["trials"].append(
                    dict(
                        radius=radius,
                        stage="projection",
                        accepted=False,
                        error="No negative restoration directional derivative",
                        projection=projection,
                    )
                )
                continue
            for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
                with torch.no_grad():
                    model.logits.copy_(old_z)
                    model.logits[model.active] = old_z[model.active] + alpha * p
                candidate = model().detach()
                passed, audit, failures = constraints.guards(
                    candidate, baseline_audit, baseline_n=before_n
                )
                trial = dict(
                    radius=radius,
                    alpha=alpha,
                    projection=projection,
                    cheap_initial_pass=passed,
                    cheap_failures=failures,
                    predicted_decrease=float(-alpha * gz[model.active] @ p),
                    predicted_amplitude_decrease=float(-gn @ (candidate - before_n)),
                    delta_N0_Linf=float((candidate - before_n).abs().max()),
                    delta_N0_L2=float((candidate - before_n).norm()),
                    trust_logit_norm=float(alpha * p.norm()),
                    initial_constraints_after=audit,
                    accepted=False,
                )
                entry["trials"].append(trial)
                atomic_json(output / "restoration.json", summary)
                if not passed:
                    continue
                formal_ok, initial_formal, _ = formal_initial_guard(
                    r, candidate, k, config, before_n
                )
                trial["formal_initial"] = initial_formal
                if not formal_ok:
                    trial["stage"] = "independent_initial_rejection"
                    atomic_json(output / "restoration.json", summary)
                    continue
                print(
                    "Initial guards passed; actual high-budget BK",
                    iteration,
                    radius,
                    alpha,
                    flush=True,
                )
                f, s, rec = evaluate_and_save(
                    folder / f"trial_{radius:g}_{alpha:g}", r, candidate, bk, 100000, 7, obj, config
                )
                after = rec["metrics"]
                trial.update(
                    after=after,
                    formal_after=rec["formal_metrics"],
                    actual_decrease=metrics["focused"] - after["focused"],
                )
                if not primary_improves(metrics, after):
                    trial["stage"] = "real_primary_not_improved"
                    atomic_json(output / "restoration.json", summary)
                    continue
                trial["accepted"] = True
                trial["stage"] = "actual_negative_restoration_update"
                trial["improvement_class"] = (
                    "partial_depth_improvement_count_not_reduced"
                    if after["negative_points"] >= metrics["negative_points"]
                    else "negative_depth_and_count_improved"
                )
                accepted = True
                entry["after"] = after
                entry["status"] = "accepted"
                summary["accepted_updates"] += 1
                torch.save(
                    dict(
                        N0=candidate.cpu(),
                        logits=model.logits.detach().cpu(),
                        gradient_N0=gn.cpu(),
                        raw_direction=(-gz[model.active] / gz[model.active].norm()).cpu(),
                        projected_direction=p.cpu(),
                        r=r.cpu(),
                        k=k.cpu(),
                        y=f.y.cpu(),
                        NrY=f.N.cpu(),
                        spectrum=s.cpu(),
                    ),
                    folder / "accepted.pt",
                )
                atomic_json(output / "restoration.json", summary)
                cross = []
                for samples, seed in ((100000, 59), (500000, 7), (500000, 59)):
                    if iteration == 0:
                        prior = PREVIOUS / f"cross_mc{samples}_seed{seed}_initial"
                        if (prior / "state.pt").exists():
                            data = torch.load(prior / "state.pt", weights_only=False)
                            assert torch.equal(data["N0"], n0.cpu()), (
                                "Cross-validation baseline is not original initial"
                            )
                            prior_metrics = violation_metrics(
                                data["spectrum"].cuda(), data["y"].cuda(), obj
                            )
                        else:
                            _, _, prior_record = evaluate_and_save(
                                output / f"baseline_mc{samples}_seed{seed}",
                                r,
                                n0,
                                bk,
                                samples,
                                seed,
                                obj,
                                config,
                            )
                            prior_metrics = prior_record["metrics"]
                    else:
                        prior_metrics = json.loads(
                            (
                                output
                                / f"update_{iteration - 1:02d}"
                                / f"cross_mc{samples}_seed{seed}"
                                / "record.json"
                            ).read_text()
                        )["metrics"]
                    _, _, validation = evaluate_and_save(
                        folder / f"cross_mc{samples}_seed{seed}",
                        r,
                        candidate,
                        bk,
                        samples,
                        seed,
                        obj,
                        config,
                    )
                    good = primary_improves(prior_metrics, validation["metrics"])
                    cross.append(
                        dict(
                            samples=samples,
                            seed=seed,
                            before=prior_metrics,
                            after=validation["metrics"],
                            formal_after=validation["formal_metrics"],
                            primary_improves=good,
                        )
                    )
                    entry["cross_validation"] = cross
                    atomic_json(output / "restoration.json", summary)
                    print("Cross validation", iteration, samples, seed, good, flush=True)
                entry["cross_validated"] = all(c["primary_improves"] for c in cross)
                atomic_json(output / "restoration.json", summary)
                if not entry["cross_validated"]:
                    summary["uncompleted"].append(
                        "Further updates not executed because the first required cross-validation condition failed"
                    )
                    summary["status"] = "cross_validation_failed"
                    atomic_json(output / "restoration.json", summary)
                    return summary
                break
            if accepted:
                break
        if not accepted:
            with torch.no_grad():
                model.logits.copy_(old_z)
            entry["status"] = "no_certified_constrained_descent"
            summary["uncompleted"].append(
                "No candidate passed projection, all initial guards and actual high-budget primary descent; requested later updates not executed"
            )
            summary["status"] = "blocked"
            atomic_json(output / "restoration.json", summary)
            break
    else:
        summary["status"] = "completed_requested_updates"
    torch.save(
        dict(original=n0.cpu(), final=model().detach().cpu(), r=r.cpu(), k=k.cpu(), C2=bk.C2),
        output / "final_initial.pt",
    )
    atomic_json(output / "restoration.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(DEFAULT))
    parser.add_argument("--analyze-budget", type=int, choices=[2048, 100000, 500000])
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--radius", type=float, default=0.001)
    parser.add_argument("--proposal-norm", type=float)
    parser.add_argument("--optimize", action="store_true")
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--radii", type=float, nargs="+", default=[0.0001, 0.00003, 0.00001])
    args = parser.parse_args()
    try:
        if args.analyze_budget:
            analyze_budget(Path(args.output), args.analyze_budget)
        elif args.probe:
            probe_projection(Path(args.output), args.radius, args.proposal_norm)
        elif args.optimize:
            restoration_experiment(Path(args.output), args.updates, args.radii)
    except Exception:
        path = Path(args.output)
        path.mkdir(parents=True, exist_ok=True)
        mode = (
            "analysis_" + str(args.analyze_budget)
            if args.analyze_budget
            else "optimization"
            if args.optimize
            else "projection"
        )
        (path / f"failure_{mode}_{time.time_ns()}.txt").write_text(traceback.format_exc())
        raise
