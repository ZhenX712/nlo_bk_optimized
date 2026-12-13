"""Reconstruct stalled working sets without changing their solver or acceptance."""

import numpy as np
import torch
from multi_rapidity_search import coordinate_scale
from physical_amplitude import ROOT, H, atomic_json, base, read
from refiner_archive import Q
from verify_constrained_candidates import gamma_extrema_audit


def run():
    original_state = base.torch.load(
        H / "physical_input.pt", map_location="cpu", weights_only=False
    )
    r, original, k = [original_state[x] for x in ("r", "N0", "k")]
    from direct_initial_state_optimization import FullGridLogits, SpectralObjective

    obj = object.__new__(SpectralObjective)
    obj.r, obj.k = r, k
    obj.config = read(H / "input_provenance.json")["formal_config"]
    obj.plan = torch.load(
        base.PREVIOUS / "filon_plan.pt", map_location="cpu", weights_only=False, mmap=True
    )
    obj.scale = (0.01 / (1 + (k / 2).square()).square()).clamp_min(1e-9)
    obj.slope_scale = ((obj.scale[:-1] + obj.scale[1:]) / 2).clamp_min(1e-8)
    model = FullGridLogits(original)
    torch.set_num_threads(2)
    for f in sorted(Q.glob("**/qp.working_qp.npz")):
        out = f.parent / "working_set_diagnostic.json"
        if out.exists() or not (f.parent / "proposal.json").exists():
            continue
        p = read(f.parent / "proposal.json")
        if "error" not in p:
            continue
        spec = read(f.parent / "design.json")
        before = np.load(ROOT / spec["parent"] / "candidate.npz")
        # These failed proposals in the regression branch use the unchanged archive anchor.
        if "positivity" not in f.parts:
            continue
        with torch.no_grad():
            model.logits.copy_(torch.from_numpy(before["logits"]).to(r.device))
        n = model().detach()
        jac = torch.autograd.grad(model().sum(), model.logits)[0]
        scale = coordinate_scale(jac, n, model.active, "B", spec["damping"])
        q = np.load(f)
        calls = []
        try:
            step, meta = base.project_qp(
                q["direction"], q["A"], q["b"], float(q["radius"]), diagnostics=calls
            )
        except RuntimeError as e:
            atomic_json(out, dict(error=str(e), stage="working QP re-solve"))
            continue
        z = model.logits.detach().clone()
        z[model.active] += torch.from_numpy(step).to(r.device) * scale[model.active]
        v = torch.func.functional_call(model, {"logits": z}).detach()
        cs = base.InitialConstraints(
            r, original, obj, extra_log_r=np.load(f.parent / "extra_log_r.npy")
        )
        constraints = cs.audit(v)
        extrema = gamma_extrema_audit(r, v)
        A = q["A"]
        norm = np.linalg.norm(A, axis=1)
        active = np.where(abs(A @ step - q["b"]) < 1e-10 * norm * float(q["radius"]))[0]
        sv = (
            np.linalg.svd(A[active] / norm[active, None], compute_uv=False)
            if len(active)
            else np.array([])
        )
        record = dict(
            original_error=p["error"],
            QP=meta,
            nonlinear_initial=constraints,
            continuous_gamma=extrema,
            active_rows=int(len(active)),
            rank=int(np.linalg.matrix_rank(A[active] / norm[active, None])) if len(active) else 0,
            raw_linear_error=float((A @ step - q["b"]).max()),
            diagnostic_only=True,
            reconstruction_device="CPU, possible sigmoid/summation rounding differences",
            family_errors=read(f.parent / "qp.progress.json")["linearized_group_error"],
        )
        atomic_json(out, record)
        np.savez_compressed(
            f.parent / "working_set_reconstruction.npz",
            N0=v.cpu(),
            logits=z.cpu(),
            step=step,
            singular_values=sv,
        )
        print(
            f.parent, record["original_error"], constraints["passed"], extrema["passed"], flush=True
        )


if __name__ == "__main__":
    run()
