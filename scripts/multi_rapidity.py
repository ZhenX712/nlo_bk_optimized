"""Experimental multi-rapidity restoration. No change to the BK or Filon operators."""

import argparse
import json
import time
import traceback

import adaptive_restoration as ad
import numpy as np
import torch
from adaptive_restoration import (
    CONFIGS,
    ROOT,
    H,
    R,
    atomic_json,
    base,
    digest,
    pt,
    read,
    rel,
    saved,
)
from restoration_long import audit_grid

M = ROOT / "results/multi_rapidity_restoration"
BASE = M / "baseline"
STEP = read(R / "accepted_updates/step_13.json")
OLD = ROOT / STEP["source"]


def prepare():
    for name in (
        "baseline",
        "performance",
        "proposals",
        "accepted_updates",
        "rejected_updates",
        "metric",
        "analysis",
        "initial_gauss_cache",
        "long_rapidity_validation",
        "mechanism",
        "gamma",
        "radial_attribution",
    ):
        (M / name).mkdir(parents=True, exist_ok=True)


def event(name, **kwargs):
    (M / "performance").mkdir(parents=True, exist_ok=True)
    rec = dict(t=time.time(), event=name, **kwargs)
    print(rec, flush=True)
    with (M / "performance/events.jsonl").open("a") as f:
        f.write(json.dumps(rec, allow_nan=False) + "\n")


def focus(x):
    return base.POLICY.focused_penalty({"residual": x}, topk=32, margin=0.0)


def terms(s, obj):
    positive = base.negative_residuals(s, obj)
    strict = base.strict_slope_residuals(s, obj)
    per = torch.stack([focus(v) for v in positive])
    # Preserve each rapidity's maximum + Top-32. Worst slice gets one extra term.
    return per, per.sum() + per.max(), strict, positive


def audit(s, y, obj):
    s = s.detach()
    per, total, slopes, pos = terms(s, obj)
    metrics = base.violation_metrics(s, y, obj)
    grid = audit_grid(y.cpu().numpy(), obj.k.cpu().numpy(), s.cpu().numpy(), obj.config)
    for i, (row, q) in enumerate(zip(metrics["by_y"], grid["rows"], strict=True)):
        assert (
            row["negative_points"] == q["negative"]
            and row["strict_decrease_violations"] == q["strict"]
        )
        j = int(slopes[i].argmax())
        row.update(
            y=q["y"],
            intervals=q["intervals"],
            width=q["width"],
            flat=q["flat"],
            formal_fail=q["original_fail"],
            formal_minimum=q["original_min"],
            positivity=float(per[i]),
            shape=float(focus(slopes[i])),
            slope_max=float(slopes[i].max()),
            slope_k=float(obj.k[j]),
            positive_residual_max=float(pos[i].max()),
        )
    metrics.update(
        joint=float(total),
        worst_focused_y=round(float(y[per.argmax()]), 8),
        low_shape=float(focus(slopes[1])),
        formal_pass_observed=grid["formal_pass_observed"],
        all_strict=grid["all_strict"],
        all_positive=grid["all_positive"],
    )
    return metrics


class Experiment(ad.Run):
    log_event = staticmethod(event)
    maxy = 3.0

    def __init__(self):
        prepare()
        self.r, self.original, self.k, self.bk, self.cfg, self.obj, self.model = base.setup(H)
        self.c = base.InitialConstraints(self.r, self.original, self.obj)
        self.rn = self.r.cpu().numpy()
        self.kn = self.k.cpu().numpy()
        self.restore(OLD, event=event)
        assert STEP["status"] == "accepted" and STEP["index"] == 13
        assert read(OLD / "validation.json")["status"] == "cross_validated"
        qp = pt(OLD / "qp.pt")
        meta = read(OLD / "qp.json")
        assert meta["radius"] == STEP["radius"]
        assert torch.equal(self.g["N0"], self.n.cpu())
        self.historical_gradient = self.gn.detach()
        self.historical_qp = qp
        if not (BASE / "proposal.json").exists():
            np.savez_compressed(
                BASE / "candidate.npz",
                N_after=self.n.cpu(),
                logits=self.z.cpu(),
                jacobian=self.jac.cpu(),
                r=self.rn,
                mask=self.model.active.cpu(),
            )
            checks = {
                rel(p): digest(p)
                for p in [
                    OLD / name
                    for name in (
                        "after_gradients.pt",
                        "accepted.pt",
                        "qp.pt",
                        "qp.json",
                        "kkt.json",
                        "proposal.json",
                        "validation.json",
                    )
                ]
            }
            atomic_json(
                BASE / "proposal.json",
                dict(
                    parent=rel(OLD),
                    passed=True,
                    experimental=True,
                    restored_step=STEP,
                    old_y2_loss=self.g["record"]["loss"],
                    old_y2_gradient_used_for_search=False,
                    C2=self.bk.C2,
                    checksums=checks,
                    audit=self.audit,
                    kkt=read(OLD / "proposal.json")["kkt"],
                    qp_fields=list(qp),
                ),
            )
        self.graph = None
        self.gn = self.gz = None

    def inspect(self, path, mc, seed):
        d = saved(path, mc, seed)
        result = d / "audit.json"
        if result.exists():
            return read(result)
        details = self.evaluate(path, mc, seed, event=self.log_event)
        state = pt(d / "state.pt")
        y = state["y"].cuda()
        assert len(y) == 1 + round(self.maxy / self.bk.DE_SOLVER_STEP) and abs(float(y[-1]) - self.maxy) < 1e-12
        independent = np.load(d / "formal_spectra.npz")
        series = {
            "Filon": state["spectrum"],
            **{k: torch.from_numpy(independent[k]) for k in ["Gauss24", "Gauss40"]},
        }
        rec = {k: audit(s.cuda(), y, self.obj) for k, s in series.items()}
        if path == BASE:
            prev = pt(saved(OLD, mc, seed) / "state.pt")
            assert torch.equal(prev["NrY"], state["NrY"][:11])
            rec["max_spectrum_prefix_error"] = float(
                abs(prev["spectrum"] - state["spectrum"][:11]).max()
            )
        rec["timing"] = {
            k: details[k] for k in ("forward_s", "forward_peak_bytes", "formal_audit_s")
        }
        atomic_json(result, rec)
        return rec

    def graph_for(self, path):
        if self.graph and self.graph[0] == path:
            return self.graph[1:]
        folder = saved(path, *CONFIGS[0])
        plan = pt(folder / "replay.pt").to("cuda")
        state = pt(folder / "state.pt")
        n = state["N0"].cuda().requires_grad_()
        flow, s, timing = base.forward(
            self.r, n, self.bk, *CONFIGS[0], self.obj, replay=plan, gradient=True, maxy=self.maxy
        )
        assert torch.equal(flow.N.detach().cpu(), state["NrY"])
        assert torch.equal(s.detach().cpu(), state["spectrum"])
        self.graph = (path, n, flow, s)
        self.log_event("replay_for_vjp", path=rel(path), **timing)
        return n, flow, s

    def vjp(self, path, n, f, s, name, value, index=None):
        dest = path / "gradients"
        dest.mkdir(exist_ok=True)
        target = dest / (name + ".npz")
        if target.exists():
            result = np.load(target)
            assert float(result["value"]) == float(value.detach())
            return result["N0"]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        ds, dy = torch.autograd.grad(value, (s, f.N), retain_graph=True)
        # The solver returns torch.stack(history). A single-slice VJP needs only
        # its own incoming graph edge. The original checkpoint adjoints then
        # traverse every accepted stage up to that slice, skipping its future.
        if index is not None:
            assert not bool(dy[:index].any() | dy[index + 1 :].any())
            assert f.N.grad_fn.name().startswith("StackBackward")
            fn, output_nr = f.N.grad_fn.next_functions[index]
            edge = torch.autograd.graph.GradientEdge(fn, output_nr)
            gn = torch.autograd.grad(edge, n, dy[index], retain_graph=True)[0]
        else:
            gn = torch.autograd.grad(f.N, n, dy, retain_graph=True)[0]
        gz = gn * self.jac
        assert all(torch.isfinite(x).all() and x.dtype == torch.float64 for x in (gn, gz, ds, dy))
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t
        np.savez_compressed(
            dest / (name + ".tmp.npz"),
            N0=gn.cpu(),
            logits=gz.cpu(),
            value=float(value.detach()),
            dS=ds.cpu(),
            dN_direct=dy.cpu(),
            seconds=elapsed,
            peak_bytes=torch.cuda.max_memory_allocated(),
        )
        (dest / (name + ".tmp.npz")).replace(target)
        self.log_event(
            "vjp",
            path=rel(path),
            name_of_loss=name,
            seconds=elapsed,
            value=float(value.detach()),
            norm=float(gn.norm()),
            logit_norm=float(gz.norm()),
            peak_bytes=torch.cuda.max_memory_allocated(),
        )
        return gn.cpu().numpy()

    def gradients(self, path, mode):
        n, f, s = self.graph_for(path)
        assert torch.equal(n.detach(), self.n)
        per, joint, slopes, pos = terms(s, self.obj)

        def take(name, v, i=None):
            return self.vjp(path, n, f, s, name, v, i)

        if mode in ("core", "all"):
            low = focus(slopes[1])
            if low.detach() > 0:
                take("early", low, 1)
            else:
                take("early_guard", slopes[1].max(), 1)
            take("joint", joint)
        if mode in ("diagnose", "all"):
            worst = base.worst_interval(
                s.detach(), f.y, self.k, self.cfg["constraints"]["positive_floor"]
            )
            atomic_json(path / "gradients/worst.json", worst)
            for i in torch.where(per.detach() > 0)[0].tolist():
                take(f"positive_{i:02d}", per[i], i)
            idx = worst["iy"]
            lo, hi = worst["left"], worst["right"] + 1
            if hi - lo >= 32 and not bool((pos[idx, :lo] > 0).any() | (pos[idx, hi:] > 0).any()):
                atomic_json(
                    path / "gradients/worst_alias.json",
                    dict(
                        source=f"positive_{idx:02d}",
                        reason="all positive residuals are inside this interval",
                    ),
                )
            else:
                take("worst_band", focus(pos[idx, lo:hi]), idx)
            w = int(per.detach().argmax())
            take("worst_point", -s[idx, s[idx].detach().argmin()], idx)
            for i in [9]:
                if not bool(per[i].detach() > 0):
                    take(f"guard_positive_{i:02d}", pos[i].max(), i)
            take("guard_shape_02", slopes[2].max(), 2)
            i = max(range(2, len(s)), key=lambda j: float(focus(slopes[j].detach())))
            take(f"shape_{i:02d}", focus(slopes[i]), i)
            if w != i:
                take(f"shape_{w:02d}", focus(slopes[w]), w)
            else:
                take("shape_09", focus(slopes[9]), 9)
            total = sum(
                np.load(path / "gradients" / f"positive_{j:02d}.npz")["N0"]
                for j in torch.where(per.detach() > 0)[0].tolist()
            )
            peak = np.load(path / "gradients" / f"positive_{w:02d}.npz")["N0"]
            direct = np.load(path / "gradients/joint.npz")["N0"]
            closure = float(np.linalg.norm(total + peak - direct) / np.linalg.norm(direct))
            np.savez_compressed(
                path / "gradients/positive_sum.npz",
                N0=total,
                logits=total * self.jac.cpu().numpy(),
                value=float(per.detach().sum()),
                seconds=0.0,
            )
            atomic_json(path / "gradients/closure.json", dict(relative_L2=closure, peak_index=w))
            assert closure < 1e-9


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["primary", "cross", "diagnose"])
    args = parser.parse_args()
    event("start", mode=args.mode)
    try:
        run = Experiment()
        if args.mode == "cross":
            for mc, seed in CONFIGS[1:]:
                run.inspect(BASE, mc, seed)
        else:
            run.inspect(BASE, *CONFIGS[0])
            run.gradients(BASE, "core" if args.mode == "primary" else "diagnose")
        event("complete", mode=args.mode)
    except BaseException:
        event("interrupted", mode=args.mode, error=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
