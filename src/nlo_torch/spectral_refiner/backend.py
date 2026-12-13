"""Adapter to the existing, audited experimental QP and trust-region implementation.

Requires the repository checkout and its archived Filon plan. Importing the
public tensor/objective module alone does not load these artifacts.
"""

import hashlib
import importlib
import json
import shutil
import sys
import time
from dataclasses import asdict, replace
from enum import Enum
from pathlib import Path

import numpy as np
import torch


def bind_experiment(api, initial, output):
    """Never reuse a cached trajectory for a different input or physical setup."""

    def tensor_hash(value):
        a = value.detach().cpu().contiguous().numpy()
        return hashlib.sha256(a.tobytes()).hexdigest()

    cfg = api.config
    data = dict(
        version=1,
        r=tensor_hash(api.r),
        k=tensor_hash(api.k),
        N0=tensor_hash(initial),
        bk={k: v.name if isinstance(v, Enum) else v for k, v in asdict(cfg.bk).items()},
        physics=cfg.physics,
        maxy=cfg.maxy,
        objective=cfg.objective,
        rapidities=list(cfg.rapidities),
        protect_through=cfg.protect_through,
        strict_certificate=(
            None if cfg.strict_certificate is None else tensor_hash(cfg.strict_certificate)
        ),
        smooth_certificate=(
            None
            if cfg.smooth_certificate is None
            else {k: tensor_hash(v) for k, v in cfg.smooth_certificate.items()}
        ),
        HERA_allowance=cfg.hera_allowed_increase,
        HERA_fitted=bool(cfg.provenance.get("HERA_fitted")),
    )
    # Normalize tuples and JSON-compatible scalars before comparison.
    data = json.loads(json.dumps(data, sort_keys=True, allow_nan=False))
    path = output / "input_binding.json"
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise ValueError(
                "Output is bound to a different input/configuration; use a new directory"
            )
        return
    # Earlier experiment archives predate this guard. Check their original input
    # and configuration before adding a binding; do not trust cached spectra alone.
    prior = output / "start/candidate.npz"
    if prior.exists():
        with np.load(prior) as old:
            for key, now in [("r", api.r), ("N_after", initial)]:
                if not np.array_equal(old[key], now.detach().cpu().numpy()):
                    raise ValueError("Existing experiment has a different initial state/grid")
        config = output / "config.json"
        if config.exists():
            previous = json.loads(config.read_text())
            for key in ("bk", "physics", "maxy", "objective", "protect_through"):
                if key in previous and previous[key] != data[key]:
                    raise ValueError(f"Existing experiment has a different {key}")
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def restored_support(snapshot, *, reviewed=False):
    """A resume cannot promote intervals excluded by numerical certification."""
    if reviewed and "strict_approved" not in snapshot:
        raise ValueError(
            "Legacy resume lacks the reviewed support; start a new independently audited experiment"
        )
    return tuple(
        snapshot.get(f"{name}_approved", snapshot[f"{name}_restore"])
        for name in ("strict", "positivity")
    )


def legacy(name):
    scripts = Path(__file__).resolve().parents[3] / "scripts"
    if not scripts.is_dir():
        raise RuntimeError("Experimental optimizer requires the source checkout")
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    return importlib.import_module(name)


class PlanObjective:
    def spectra(self, n):
        from nlo_torch.numerics.momentum_differentiable import fourier_bessel_differentiable

        return fourier_bessel_differentiable(self.r[:-1], n[..., :-1], self.k, plan=self.plan)


def objective(api):
    root = Path(api.config.output)
    if api.plan is None:
        root.mkdir(parents=True, exist_ok=True)
        base = legacy("constrained_initial_state_optimization")
        direct = legacy("direct_initial_state_optimization")
        # Use the original plan only if grids match exactly.
        source = base.PREVIOUS / "filon_plan.pt"
        if source.exists():
            plan = torch.load(source, map_location="cpu", weights_only=False, mmap=True)
            if torch.equal(plan.r, api.r[:-1].cpu()) and torch.equal(plan.k, api.k.cpu()):
                api.plan = plan.to(api.r.device)
        if api.plan is None:
            obj = direct.SpectralObjective(api.r, api.k, api.config.physics, root)
            api.plan = obj.plan
            return obj
    obj = PlanObjective()
    obj.r, obj.k, obj.config, obj.plan = api.r, api.k, api.config.physics, api.plan
    obj.scale = (0.01 / (1 + (api.k / 2).square()).square()).clamp_min(1e-9)
    obj.slope_scale = ((obj.scale[:-1] + obj.scale[1:]) / 2).clamp_min(1e-8)
    # Bands are inherited unchanged from the formal physics configuration.
    obj.bands = [(0.01, 0.1), (0.1, 1.0), (1.0, 10.0), (10.0, 20.0), (20.0, 100.0000001)]
    return obj


def refine(api, N0, resume=None):
    from .api import RefinerResult
    from .objectives import classify_spectra, restoration_terms

    mod = legacy("numerical_search")
    base = mod.base if hasattr(mod, "base") else legacy("constrained_initial_state_optimization")
    search = legacy("physical_search")
    old = legacy("physical_amplitude")
    cfg = api.config
    if resume and (Path(resume) / "hera.json").exists() and not cfg.provenance.get("HERA_fitted"):
        raise ValueError("Resume must retain the existing HERA protection provenance")
    reference = old.pt(old.H / "physical_input.pt")
    if not torch.equal(api.r.cpu(), reference["r"]) or not torch.equal(api.k.cpu(), reference["k"]):
        raise ValueError(
            "The experimental optimizer certifies the original 571/8002 grids. "
            "evaluate supports other grids with a matching Filon plan."
        )
    formal = old.read(old.H / "input_provenance.json")["formal_config"]
    for family in ("constraints", "physics", "fourier"):
        if cfg.physics.get(family) != formal[family]:
            raise ValueError(f"The current optimizer requires the unchanged formal {family}")
    if cfg.bk.DE_SOLVER_STEP != 0.2:
        raise ValueError("Experimental optimization requires the certified 0.2 output grid")
    out = Path(cfg.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    bind_experiment(api, N0, out)
    (out / "initial_gauss_cache").mkdir(exist_ok=True)

    def event(name, **kw):
        entry = dict(event=name, t=time.time(), **kw)
        print(json.dumps(entry, allow_nan=False), flush=True)
        with (out / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(entry, allow_nan=False) + chr(10))

    class Engine(mod.Margin):
        result_root = out
        log_event = staticmethod(event)
        maxy = cfg.maxy

        def __init__(self):
            self.r, self.k = api.r, api.k
            self.rn, self.kn = [a.detach().cpu().numpy() for a in (self.r, self.k)]
            self.bk = replace(cfg.bk, MCINTPOINTS=cfg.configurations[0][0])
            self.cfg = cfg.physics
            self.obj = objective(api)
            self.original = N0.detach().clone()
            self.model = base.FullGridLogits(self.original)
            self.c = base.InitialConstraints(self.r, self.original, self.obj)
            self.graph = None
            self.den = legacy("adjacent_spectrum").denominator(self.kn)
            prior = mod.D / "calibration.npz"
            # A prior is a search-control estimate, not a new physical bound.
            if prior.exists() and np.array_equal(np.load(prior)["k"], self.kn):
                self.cal = dict(np.load(prior))
            else:
                self.cal = dict(
                    rounding=np.zeros(len(self.kn) - 1), quadratic=np.zeros(len(self.kn) - 1)
                )
            self.selected = cfg.objective
            self.hera_before = None
            self.strict_support = None
            self.positivity_support = None

        def scalar(self, s):
            mask = cfg.smooth_certificate or {}
            if self.selected == "smoothness" and not mask:
                # Baseline audit only; the caller returns no_confirmed_target.
                return s.sum() * 0.0
            if self.selected == "auto":
                p, t = (
                    base.negative_residuals(s, self.obj),
                    base.strict_slope_residuals(s, self.obj),
                )
                if not bool((p > 0).any() | (t > 0).any()) and not mask:
                    return s.sum() * 0.0
            return restoration_terms(
                s,
                self.k,
                objective=self.selected,
                floor=self.cfg["constraints"]["positive_floor"],
                margin=self.cfg["constraints"]["monotonicity_margin"],
                rapidity_indices=(
                    list(range(len(s)))
                    if cfg.objective == "auto"
                    else [
                        round(y / self.bk.DE_SOLVER_STEP) for y in cfg.rapidities if y <= self.maxy
                    ]
                    or list(range(len(s)))
                ),
                smooth_support=mask.get("support"),
                smooth_floor=mask.get("error"),
                strict_support=self.strict_support,
                positivity_support=self.positivity_support,
            )[0]

        def gradient_path(self, path):
            return path

        def inspect(self, path, mc, seed):
            result = super().inspect(path, mc, seed)
            for method in ("Filon", "Gauss24", "Gauss40"):
                result[method]["refiner_loss"] = float(
                    self.scalar(
                        torch.from_numpy(old.spectrum(path, mc, seed, method)).to(self.r.device)
                    )
                )
            old.atomic_json(old.saved(path, mc, seed) / "audit.json", result)
            return result

        def set_parent(self, path):
            self.parent = Path(path)
            z = np.load(self.parent / "candidate.npz")
            with torch.no_grad():
                self.model.logits.copy_(torch.from_numpy(z["logits"]).to(self.r.device))
            self.z = self.model.logits.detach().clone()
            self.n = self.model().detach()
            assert np.array_equal(self.n.cpu(), z["N_after"])
            self.jac = torch.autograd.grad(self.model().sum(), self.model.logits)[0]
            self.audit = self.c.audit(self.n)
            g = np.load(self.parent / "gradients/joint.npz")
            self.gn, self.gz = [
                torch.from_numpy(g[key]).to(self.r.device) for key in ("N0", "logits")
            ]
            self.priors = {}

        def gradients(self, path, mode):
            n, f, s = self.graph_for(path)
            assert torch.equal(n.detach(), self.n)
            if mode in ("core", "all"):
                self.vjp(path, n, f, s, "joint", self.scalar(s))
                self.vjp(
                    path,
                    n,
                    f,
                    s,
                    "early_guard",
                    base.strict_slope_residuals(s, self.obj)[1].max(),
                    1,
                )

        def local_vjps(self, path):
            cache = path / "gradients/protection.json"
            if cache.exists() and (path / "gradients/protection_v2.json").exists():
                return
            n, f, s = self.graph_for(path)
            slopes = base.strict_slope_residuals(s, self.obj)
            positive = base.negative_residuals(s, self.obj)
            allsl = torch.stack(
                [
                    base.strict_slope_residuals(
                        torch.from_numpy(old.spectrum(path, *c, "Filon")).to(self.r.device),
                        self.obj,
                    )
                    for c in cfg.configurations
                ]
            )
            rows = []
            # One actual worst point per relevant rapidity. Nonlinear checks
            # still cover every interval of every slice and configuration.
            relevant = set(
                round(y / self.bk.DE_SOLVER_STEP) for y in cfg.rapidities if y <= self.maxy
            )
            if cfg.objective == "auto" and self.selected == "strict":
                relevant = {i for i in range(1, len(s)) if float(allsl[:, i].max()) > 0}
            relevant.update(
                i
                for i in range(1, len(s))
                if float(f.y[i]) <= cfg.protect_through + 1e-9 and i in (1, 5, 6, 7)
            )
            for i in sorted(relevant):
                worst = allsl[:, i].max(0).values
                if (
                    self.selected == "strict"
                    and self.strict_support is not None
                    and float(worst.max()) > 0
                ):
                    if not bool(self.strict_support[i].any()):
                        continue
                    worst = torch.where(self.strict_support[i], worst, -torch.inf)
                j = int(worst.argmax())
                name = f"shape_{i}_{j}"
                self.vjp(path, n, f, s, name, slopes[i, j], i)
                rows.append(
                    dict(name=name, value=float(allsl[:, i, j].max()), family="strict", i=i, j=j)
                )
            for i in range(1, len(s)):
                if float(positive[i].max()) <= 0 and float(positive[i].max()) > -0.03:
                    j = int(positive[i].argmax())
                    name = f"positive_guard_{i}_{j}"
                    self.vjp(path, n, f, s, name, positive[i, j], i)
                    rows.append(
                        dict(name=name, value=float(positive[i, j]), family="positive", i=i, j=j)
                    )
            flanks = legacy("physical_edges").flanks(self, path)
            for item in flanks["rows"]:
                rows.append(
                    dict(name=item["name"], value=item["worst"], family="strict", bound=0.0)
                )
            if self.selected == "strict":
                joint = legacy("multi_rapidity").terms(s, self.obj)[1]
                self.vjp(path, n, f, s, "positivity_total_guard", joint)
                rows.append(
                    dict(
                        name="positivity_total_guard",
                        value=float(joint.detach()),
                        family="positive",
                        bound=0.0,
                    )
                )
            old.atomic_json(cache, rows)
            old.atomic_json(path / "gradients/protection_v2.json", dict(reused_flanks=True))

        def design(self, radius, dest):
            calibrated = []
            for file in sorted(dest.parent.glob("try_*/qp.working_qp.npz")):
                if file.parent == dest or not (file.parent / "proposal.json").exists():
                    continue
                spec = old.read(file.parent / "design.json")
                if spec["parent"] != old.rel(self.parent):
                    continue
                cache = file.parent / "nonlinear_curvature.npz"
                if cache.exists():
                    self.cal["quadratic"] = np.maximum(
                        self.cal["quadratic"], np.load(cache)["curvature"]
                    )
                    calibrated.append(str(cache))
                    continue
                if (file.parent / "candidate.npz").exists():
                    proposed = np.load(file.parent / "candidate.npz")
                    delta = torch.from_numpy(proposed["logits"]).to(self.r.device) - self.z
                else:
                    q = np.load(file)
                    try:
                        step, _ = base.project_qp(
                            q["direction"], q["A"], q["b"], float(q["radius"])
                        )
                    except RuntimeError:
                        continue
                    scale = legacy("multi_rapidity_search").coordinate_scale(
                        self.jac, self.n, self.model.active, "B", spec["damping"]
                    )
                    delta = torch.zeros_like(self.z)
                    delta[self.model.active] = (
                        torch.from_numpy(step).to(self.r.device) * scale[self.model.active]
                    )

                def residual(u):
                    amplitude = torch.func.functional_call(self.model, {"logits": u})
                    return self.c.families(amplitude)["Y0_strict_decrease"]

                start, tangent = torch.autograd.functional.jvp(residual, self.z, delta)
                try:
                    error = residual(self.z + delta) - start - tangent
                except ValueError:
                    continue
                if not bool(torch.isfinite(error).all()):
                    raise FloatingPointError("Nonfinite nonlinear margin error")
                curvature = error.detach().abs().cpu().numpy() / spec["radius"] ** 2
                np.savez_compressed(cache, curvature=curvature, residual_error=error.detach().cpu())
                self.cal["quadratic"] = np.maximum(self.cal["quadratic"], curvature)
                calibrated.append(str(cache))
            # Refresh the empirical error floor on this actual initial state.
            baseline = self.c.families(self.n)["Y0_strict_decrease"].detach().cpu().numpy()
            measured = []
            for mc, seed in cfg.configurations:
                for method in ("Filon", "Gauss24", "Gauss40"):
                    a = old.spectrum(self.parent, mc, seed, method)[0]
                    measured.append(np.abs(np.diff(a) / self.den + 1e-4 - baseline))
            current = np.max(measured, axis=0)
            self.cal["rounding"] = np.maximum(self.cal["rounding"], current)
            dest.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(
                dest / "current_error_floor.npz",
                measured=current,
                prior_or_updated=self.cal["rounding"],
                curvature=self.cal["quadratic"],
            )
            old.atomic_json(
                dest / "curvature_sources.json", dict(sources=calibrated, search_only=True)
            )
            return super().design(radius, dest)

        def targets(self, metric, radius, extra=()):
            factor = min(1.0, radius / cfg.maximum_radius)
            values = {"early_guard": -0.001 * factor}
            for row in old.read(self.parent / "gradients/protection.json"):
                v = row["value"]
                if "bound" in row:
                    values[row["name"]] = row["bound"]
                    continue
                values[row["name"]] = -min(0.003, max(v, 1e-6)) * factor if v > 0 else -0.25 * v
            return values

        def compare(self, path, mc, seed):
            before, after = [self.inspect(p, mc, seed) for p in (self.parent, path)]
            records = {}
            for method in ("Filon", "Gauss24", "Gauss40"):
                a, b = before[method], after[method]
                sa, sb = [
                    torch.from_numpy(old.spectrum(p, mc, seed, method)).to(self.r.device)
                    for p in (self.parent, path)
                ]
                pa, ta = (
                    base.negative_residuals(sa, self.obj),
                    base.strict_slope_residuals(sa, self.obj),
                )
                pb, tb = (
                    base.negative_residuals(sb, self.obj),
                    base.strict_slope_residuals(sb, self.obj),
                )
                reasons = []
                if not b["refiner_loss"] < a["refiner_loss"]:
                    reasons.append("selected objective did not decrease")
                if bool(((pa <= 0) & (pb > 0)).any()):
                    reasons.append("lost positivity")
                for iy in range(len(sa)):
                    if float(ta[iy].max()) <= 0 and float(tb[iy].max()) > 0:
                        reasons.append(f"lost previously strict slice {iy}")
                last = round(cfg.protect_through / self.bk.DE_SOLVER_STEP)
                if bool(((ta[: last + 1] <= 0) & (tb[: last + 1] > 0)).any()):
                    reasons.append("lost protected strict interval")
                if cfg.objective == "positivity" or self.selected == "positivity":
                    reasons += legacy("multi_rapidity_search").policy(a, b)[0]
                else:
                    if b["joint"] > a["joint"]:
                        reasons.append("positivity restoration worsened")
                    for iy in range(1, len(sa)):
                        if float(ta[iy].max()) <= 0 and float(tb[iy].max()) > 0:
                            reasons.append(f"lost shape slice {iy}")
                    shape_rapidities = (
                        [i * self.bk.DE_SOLVER_STEP for i in range(1, len(sa))]
                        if cfg.objective == "auto"
                        else cfg.rapidities
                    )
                    for y in shape_rapidities:
                        if y > self.maxy:
                            continue
                        i = round(y / self.bk.DE_SOLVER_STEP)
                        if a["by_y"][i]["shape"] > 0 and (
                            b["by_y"][i]["shape"] >= a["by_y"][i]["shape"]
                            or b["by_y"][i]["slope_max"] >= a["by_y"][i]["slope_max"]
                        ):
                            reasons.append(f"failed shape restoration {y}")
                if a["formal_pass_observed"] and not b["formal_pass_observed"]:
                    reasons.append("lost previously passed formal window")
                records[method] = dict(
                    passed=not reasons,
                    reasons=reasons,
                    loss=[a["refiner_loss"], b["refiner_loss"]],
                    counts=[a["negative_points"], b["negative_points"]],
                    all_positive=b["all_positive"],
                    all_strict=b["all_strict"],
                    support={},
                )
            actual = before["Filon"]["refiner_loss"] - after["Filon"]["refiner_loss"]
            primary = (mc, seed) == cfg.configurations[0]
            rho = actual / old.read(path / "proposal.json")["predicted"] if primary else None
            return dict(
                before=str(old.saved(self.parent, mc, seed)),
                after=str(old.saved(path, mc, seed)),
                actual=actual,
                rho=rho,
                methods=records,
                passed=all(x["passed"] for x in records.values()) and (not primary or rho >= 0.5),
            )

    if bool((N0 == 0).any()):
        raise ValueError(
            "Exact zero is supported for BK evaluation, but the formal log-N gamma spline "
            "is undefined there. No epsilon is substituted."
        )
    old.atomic_json(
        out / "config.json",
        dict(
            C2=cfg.bk.C2,
            maxy=cfg.maxy,
            objective=cfg.objective,
            configurations=cfg.configurations,
            physics=cfg.physics,
            provenance=cfg.provenance,
            hera_allowed_increase=cfg.hera_allowed_increase,
            producer_frozen=True,
            initial_radius=cfg.initial_radius,
            maximum_radius=cfg.maximum_radius,
            updates=cfg.updates,
            attempts=cfg.attempts,
            rapidities=cfg.rapidities,
            protect_through=cfg.protect_through,
            bk={k: v.name if isinstance(v, Enum) else v for k, v in asdict(cfg.bk).items()},
            metric="B",
            metric_damping=0.001,
            adaptive_decisions_differentiated=False,
            strict_review_enabled=cfg.strict_reviewer is not None,
        ),
    )
    if cfg.smooth_certificate is not None:
        np.savez_compressed(
            out / "smooth_certificate.npz",
            **{k: v.detach().cpu() for k, v in cfg.smooth_certificate.items()},
        )
    if cfg.strict_certificate is not None:
        np.savez_compressed(out / "strict_certificate.npz", support=cfg.strict_certificate.cpu())
    run = Engine()
    if resume:
        resume = Path(resume).resolve()
        saved_state = old.pt(resume / "accepted.pt")
        if saved_state["C2"] != cfg.bk.C2 or saved_state["maxy"] != cfg.maxy:
            raise ValueError(
                "Resume requires identical C2 and maxy. Supply N0 without resume "
                "to calculate a new trajectory and its gradient."
            )
        working = out / "start"
        if not working.exists():
            shutil.copytree(resume, working)
        # Restore the exact original logits anchor, not a reconstructed anchor.
        anchor = working / "parameterization.npz"
        if anchor.exists():
            run.original = torch.from_numpy(np.load(anchor)["reference"]).to(run.r.device)
        else:
            origin = old.pt(legacy("physical_amplitude").H / "physical_input.pt")
            run.original = origin["N0"].to(run.r.device)
        run.model = base.FullGridLogits(run.original)
        run.c = base.InitialConstraints(run.r, run.original, run.obj)
        classification = working / "classification.npz"
        if classification.exists():
            with np.load(classification) as masks:
                strict, positivity = restored_support(
                    masks,
                    reviewed=(
                        cfg.strict_certificate is not None or cfg.strict_reviewer is not None
                    ),
                )
                run.strict_support = torch.from_numpy(strict).to(run.r.device)
                run.positivity_support = torch.from_numpy(positivity).to(run.r.device)
        snapshot = working / "refiner_objective.json"
        restored_objective = old.read(snapshot)["objective"] if snapshot.exists() else "positivity"
        if cfg.objective not in ("auto", restored_objective):
            raise ValueError(
                "Resume requires the same objective. Supply N0 without resume "
                "to recompute the requested objective and its gradient."
            )
        run.selected = (
            old.read(snapshot)["objective"]
            if snapshot.exists()
            else "positivity"
            if cfg.objective == "auto"
            else cfg.objective
        )
        run.set_parent(working)
        if not torch.equal(N0.detach(), run.n):
            raise ValueError("resume checkpoint differs from supplied N0")
        assert (
            float(np.load(working / "gradients/joint.npz")["value"])
            == run.inspect(working, *cfg.configurations[0])["Filon"]["refiner_loss"]
        )
    else:
        working = out / "start"
        working.mkdir(exist_ok=True)
        run.z = run.model.logits.detach().clone()
        run.n = run.model().detach()
        run.jac = torch.autograd.grad(run.model().sum(), run.model.logits)[0]
        old.atomic_json(
            working / "initial_constraints.json",
            dict(
                discrete=run.c.audit(run.n),
                continuous_gamma=legacy("verify_constrained_candidates").gamma_extrema_audit(
                    run.r, run.n
                ),
            ),
        )
        np.savez_compressed(
            working / "candidate.npz",
            r=run.rn,
            N_before=run.n.cpu(),
            N_after=run.n.cpu(),
            logits=run.z.cpu(),
            mask=run.model.active.cpu(),
        )
        np.save(working / "extra_log_r.npy", np.array([], dtype=float))
        old.atomic_json(working / "proposal.json", dict(passed=True, baseline_only=True))
        # Baseline forward is always allowed, including infeasible inputs.
        for c in cfg.configurations:
            run.inspect(working, *c)
        all_s = torch.stack(
            [
                torch.from_numpy(old.spectrum(working, *c, m)).to(run.r.device)
                for c in cfg.configurations
                for m in ("Filon", "Gauss24", "Gauss40")
            ]
        )
        decision = classify_spectra(
            all_s,
            run.k,
            floor=cfg.physics["constraints"]["positive_floor"],
            margin=cfg.physics["constraints"]["monotonicity_margin"],
        )
        run.strict_support = decision["strict"]["restore"]
        if cfg.strict_certificate is not None:
            cert = cfg.strict_certificate.to(run.r.device)
            if cert.dtype != torch.bool or cert.shape != run.strict_support.shape:
                raise ValueError("Strict certificate must match the audited rapidity/interval grid")
            run.strict_support &= cert
        if cfg.strict_reviewer is not None:
            reviewed = cfg.strict_reviewer(working, run.strict_support.detach().clone())
            if reviewed.dtype != torch.bool or reviewed.shape != run.strict_support.shape:
                raise ValueError("Strict reviewer must return the audited boolean support grid")
            run.strict_support &= reviewed.to(run.r.device)
        run.positivity_support = decision["positivity"]["restore"]
        np.savez_compressed(
            working / "classification.npz",
            **{f"{a}_{b}": v.cpu() for a, d in decision.items() for b, v in d.items()},
            strict_approved=run.strict_support.cpu(),
            positivity_approved=run.positivity_support.cpu(),
        )
        if cfg.objective == "auto":
            pos, strict = (
                base.negative_residuals(all_s, run.obj),
                base.strict_slope_residuals(all_s, run.obj),
            )
            run.selected = (
                "positivity"
                if bool((pos > 0).any())
                else "strict"
                if bool((strict > 0).any())
                else "smoothness"
            )
        if (run.selected == "smoothness" and cfg.smooth_certificate is None) or float(
            run.scalar(all_s[0])
        ) == 0.0:
            baseline = run.inspect(working, *cfg.configurations[0])
            baseline["initial_constraints"] = old.read(working / "initial_constraints.json")
            state = old.pt(old.saved(working, *cfg.configurations[0]) / "state.pt")
            old.atomic_json(
                out / "result.json",
                dict(
                    status="no_confirmed_target",
                    objective=run.selected,
                    reason="No certified support with a nonzero initial restoration objective",
                    history=[],
                    before=baseline,
                    after=baseline,
                    source=str(working),
                    HERA_preserved=False,
                ),
            )
            return RefinerResult(
                run.n,
                run.r,
                state["y"].to(run.r.device),
                state["NrY"].to(run.r.device),
                state["spectrum"].to(run.r.device),
                baseline,
                baseline,
                [],
                out,
                "no_confirmed_target",
            )
        run.parent = working
        run.gradients(working, "core")
        run.set_parent(working)
    np.savez_compressed(
        working / "parameterization.npz",
        reference=run.original.cpu(),
        active=run.model.active.cpu(),
    )
    event(
        "baseline_ready", source=str(working), objective=run.selected, initial_constraints=run.audit
    )
    before = run.inspect(working, *cfg.configurations[0])
    before["initial_constraints"] = dict(
        discrete=run.c.audit(N0.detach()),
        continuous_gamma=legacy("verify_constrained_candidates").gamma_extrema_audit(
            run.r, N0.detach()
        ),
    )
    if cfg.hera_evaluator:
        if cfg.hera_allowed_increase is None:
            raise ValueError("Specify HERA total chi2 allowance before updating")
    history = []
    parent = working
    radius = cfg.initial_radius
    for index in range(1, cfg.updates + 1):
        index_started = time.monotonic()
        ticket = out / "branches/main/accepted" / f"step_{index:02d}.json"
        if ticket.exists():
            previous = old.read(ticket)
            if previous["parent"] != old.rel(parent):
                raise ValueError("Resume parent mismatch")
            candidate = old.ROOT / previous["source"]
            if not old.pt(candidate / "accepted.pt")["C2"] == cfg.bk.C2:
                raise ValueError("Resume C2 mismatch")
            history.append(previous)
            if cfg.hera_evaluator:
                guard = old.read(candidate / "hera.json")
                if (
                    not guard["passed"]
                    or guard["after"] > guard["before"] + cfg.hera_allowed_increase
                ):
                    raise ValueError("Resume HERA guard failed")
                run.hera_before = guard["after"]
            parent = candidate
            radius = previous["next_radius"]
            continue
        run.set_parent(parent)
        if not bool(torch.isfinite(run.gz).all()):
            raise FloatingPointError("Nonfinite initial-state VJP")
        if float(run.gz[run.model.active].norm()) == 0.0:
            history.append(dict(status="stopped", reason="No nonzero resolved objective gradient"))
            event("no_direction", source=str(parent), reason="zero gradient, no descent claimed")
            break
        run.local_vjps(parent)
        accepted = None
        for trial in range(cfg.attempts):
            p = out / f"update_{index:02d}" / f"try_{trial:02d}"
            radius = min(radius, cfg.maximum_radius)
            targets = run.design(radius, p)
            proposal = run.project(p, radius, 1.0, metric="B", reference=targets)
            if (p / "candidate.npz").exists():
                z = np.load(p / "candidate.npz")
                delta = z["N_after"] - z["N_before"]
                from scipy.interpolate import make_interp_spline

                x = np.log(z["r"])
                dgamma = 0.5 * (
                    make_interp_spline(x, np.log(z["N_after"]), k=5)(x, 1)
                    - make_interp_spline(x, np.log(z["N_before"]), k=5)(x, 1)
                )
                np.savez_compressed(
                    p / "radial.npz",
                    r=z["r"],
                    N_before=z["N_before"],
                    N_after=z["N_after"],
                    gradient=z["gradient_N0"],
                    negative_gradient=-z["gradient_N0"],
                    logit_gradient=z["gradient_logits"],
                    delta=delta,
                    relative=delta / z["N_before"],
                    delta_gamma=dgamma,
                    contribution=z["gradient_N0"] * delta,
                )
            reason = "initial or QP"
            if "predicted" in proposal:
                trust = search.step_metrics(
                    p, "B", radius, {}, expected_dimension=int(run.model.active.sum())
                )
                run.margins(p)
                if proposal["passed"] and trust["within_limits"] and proposal["predicted"] > 1e-8:
                    # Local precision is the same independent MPFR diagnostic.
                    # Unsupported clipping roots fail closed and retain the trial.
                    try:
                        legacy("numerical_local").local(p)
                        veto = any(
                            x["status"] != "decreasing"
                            for x in old.read(p / "precision/verdict.json").values()
                        )
                    except ValueError as exc:
                        veto = True
                        event("unresolved_precision", path=str(p), error=str(exc))
                    if not veto:
                        val = run.check(p, configs=cfg.configurations)
                        reason = "dynamic validation"
                        hera_ok = True
                        if val["status"] == "cross_validated" and cfg.hera_evaluator:
                            if run.hera_before is None:
                                run.hera_before = float(cfg.hera_evaluator(run.n))
                            chi = float(
                                cfg.hera_evaluator(
                                    torch.from_numpy(np.load(p / "candidate.npz")["N_after"]).to(
                                        run.r.device
                                    )
                                )
                            )
                            hera_ok = chi <= run.hera_before + cfg.hera_allowed_increase
                            old.atomic_json(
                                p / "hera.json",
                                dict(
                                    before=run.hera_before,
                                    after=chi,
                                    allowance=cfg.hera_allowed_increase,
                                    passed=hera_ok,
                                ),
                            )
                            reason = "HERA protection"
                        if (
                            val["status"] == "cross_validated"
                            and cfg.provenance.get("HERA_fitted")
                            and cfg.hera_evaluator is None
                        ):
                            hera_ok = False
                            reason = "HERA total chi2 not yet verified"
                            old.atomic_json(
                                p / "provisional.json",
                                dict(reason=reason, allowance=cfg.hera_allowed_increase),
                            )
                        if val["status"] == "cross_validated" and hera_ok:
                            # Uses the existing acceptance, controller and post-update VJP.
                            (out / "branches/main/accepted").mkdir(exist_ok=True, parents=True)
                            accepted = run.accept(
                                "main", index, p, time.monotonic() - index_started
                            )
                            if cfg.hera_evaluator:
                                run.hera_before = chi
                            shutil.copy2(
                                working / "parameterization.npz", p / "parameterization.npz"
                            )
                            if (working / "classification.npz").exists():
                                shutil.copy2(
                                    working / "classification.npz", p / "classification.npz"
                                )
                            old.atomic_json(
                                p / "refiner_objective.json", dict(objective=run.selected)
                            )
                            old.atomic_json(p / "provenance.json", cfg.provenance)
                            history.append(accepted)
                            parent = p
                            radius = accepted["next_radius"]
                            break
                    else:
                        reason = "numerically uncertain or violating"
            old.atomic_json(
                p / "rejection.json", dict(status="rejected", reason=reason, radius=radius)
            )
            history.append(dict(status="rejected", path=str(p), reason=reason))
            event("rejected", path=str(p), reason=reason)
            radius /= 2
            if proposal.get("extrema", {}).get("violations", 0) and trial < 2:
                radius *= 2
            if radius < cfg.initial_radius / 16:
                break
        if accepted is None:
            break
    state = old.pt(old.saved(parent, *cfg.configurations[0]) / "state.pt")
    run.set_parent(parent)
    after = run.inspect(parent, *cfg.configurations[0])
    after["initial_constraints"] = dict(
        discrete=run.audit,
        continuous_gamma=legacy("verify_constrained_candidates").gamma_extrema_audit(run.r, run.n),
    )
    delta = run.n - N0.detach()
    initial_gradient = torch.from_numpy(np.load(working / "gradients/joint.npz")["N0"]).to(
        run.r.device
    )
    np.savez_compressed(
        out / "gradient_response.npz",
        r=run.rn,
        N_before=N0.detach().cpu(),
        N_after=run.n.cpu(),
        gradient_before=initial_gradient.cpu(),
        gradient_after=run.gn.cpu(),
        delta=delta.cpu(),
        predicted_radial_contribution=(initial_gradient * delta).cpu(),
    )
    old.atomic_json(
        out / "result.json",
        dict(
            status="improved" if any(x["status"] == "accepted" for x in history) else "stopped",
            objective=run.selected,
            history=history,
            before=before,
            after=after,
            source=str(parent),
            frozen_producer=True,
            hera_guard_configured=cfg.hera_evaluator is not None,
            hera_protected=(
                cfg.hera_evaluator is not None and any(x["status"] == "accepted" for x in history)
            ),
        ),
    )
    return RefinerResult(
        run.n,
        run.r,
        state["y"].to(run.r.device),
        state["NrY"].to(run.r.device),
        state["spectrum"].to(run.r.device),
        before,
        after,
        history,
        out,
        "improved" if parent != working else "stopped",
        run.gn,
        initial_gradient * delta,
    )
