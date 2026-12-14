"""Public tensor/file interface. Heavy experimental backend is imported lazily."""

from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch


@contextmanager
def fp64_sampling_scope():
    """SobolEngine caches its first point in PyTorch's default floating dtype."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


@dataclass
class RefinerConfig:
    output: Path
    physics: dict
    bk: Any
    maxy: float = 3.0
    objective: str = "auto"
    rapidities: tuple[float, ...] = (1.2, 1.4, 3.2, 3.4)
    configurations: tuple[tuple[int, int], ...] = (
        (100000, 7),
        (100000, 59),
        (500000, 7),
        (500000, 59),
    )
    initial_radius: float = 2.1491148355058098e-5
    maximum_radius: float = 2.1491148355058098e-5
    updates: int = 3
    attempts: int = 7
    protect_through: float = 1.4
    hera_evaluator: Any = None
    hera_allowed_increase: float | None = None
    provenance: dict = field(default_factory=dict)
    smooth_certificate: dict | None = None
    strict_certificate: torch.Tensor | None = None
    strict_reviewer: Any = None

    def __post_init__(self):
        if self.configurations != ((100000, 7), (100000, 59), (500000, 7), (500000, 59)):
            raise ValueError("Final acceptance requires all four production budgets and seeds")
        if (
            not 0 < self.initial_radius <= self.maximum_radius
            or self.updates < 0
            or self.attempts < 1
        ):
            raise ValueError("Invalid trust-region or update configuration")
        if (
            self.maxy < 0.2
            or abs(self.maxy / self.bk.DE_SOLVER_STEP - round(self.maxy / self.bk.DE_SOLVER_STEP))
            > 1e-10
        ):
            raise ValueError("maxy must end on the configured output grid")


@dataclass
class RefinerResult:
    N0: torch.Tensor
    r: torch.Tensor
    y: torch.Tensor
    N: torch.Tensor
    spectrum: torch.Tensor
    before: dict
    after: dict
    history: list
    output: Path
    status: str
    gradient: torch.Tensor | None = None
    radial_contribution: torch.Tensor | None = None


def load_initial_state(path, *, r=None, k=None, device="cuda"):
    """CSV/whitespace r,N, NPZ N0/N_after, or trusted local Torch state."""
    path = Path(path)
    if path.suffix in (".pt", ".pth"):
        d = torch.load(path, map_location="cpu", weights_only=False)
        if torch.is_tensor(d):
            d = dict(N0=d)
    elif path.suffix == ".npz":
        with np.load(path) as z:
            d = {a: z[a].copy() for a in z.files}
    else:
        first = path.read_text().splitlines()[0]
        delim = "," if "," in first else None
        try:
            a = np.loadtxt(path, delimiter=delim)
        except ValueError:
            a = np.loadtxt(path, delimiter=delim, skiprows=1)
        if a.ndim != 2 or a.shape[1] < 2:
            raise ValueError("Expected r,N columns")
        d = dict(r=a[:, 0], N0=a[:, 1])
    name = next((a for a in ("N0", "N_after", "N") if a in d), None)
    if name is None:
        raise ValueError("No full-grid initial amplitude")
    result = dict(d)
    values = d[name]
    if name == "N" and np.ndim(values) == 2:
        if "y" not in d or float(d["y"][0]) != 0.0:
            raise ValueError("A trajectory input must contain its Y=0 slice")
        values = values[0]
    result["N0"] = torch.as_tensor(values, dtype=torch.float64, device=device)
    for a, v in (("r", r), ("k", k)):
        val = d.get(a, v)
        if val is None:
            raise ValueError(f"Missing {a} grid")
        result[a] = torch.as_tensor(val, dtype=torch.float64, device=device)
    return result


class SpectralRefiner:
    def __init__(self, r, k, config: RefinerConfig, *, plan=None):
        self.r, self.k, self.config, self.plan = r, k, config, plan
        for a in (r, k):
            if a.requires_grad:
                raise ValueError("The refiner differentiates amplitudes on fixed grids")
            if (
                a.dtype != torch.float64
                or a.ndim != 1
                or not bool(torch.isfinite(a).all())
                or not bool((a.diff() > 0).all())
                or not bool((a > 0).all())
            ):
                raise ValueError("Finite ordered positive FP64 grids required")
        if r.device != k.device:
            raise ValueError("Grid devices differ")
        if config.bk.C2 <= 0:
            raise ValueError("Positive fixed C2 required")
        if plan is not None:
            if not torch.equal(plan.r.cpu(), r[:-1].cpu()) or not torch.equal(
                plan.k.cpu(), k.cpu()
            ):
                raise ValueError("Filon plan differs from the supplied radial or momentum grid")
            self.plan = plan.to(r.device)

    def _validate(self, n):
        if n.dtype != torch.float64 or n.shape != self.r.shape or n.device != self.r.device:
            raise ValueError("N0 must be an FP64 Tensor on the exact radial grid/device")
        if not bool(torch.isfinite(n).all() & ((n >= 0) & (n <= 1)).all()):
            raise ValueError("N0 must lie in [0,1] without silent clipping")

    def evaluate(
        self,
        N0,
        *,
        replay=None,
        seed=None,
        samples=None,
        target_rapidities=None,
        profile=False,
        backward_mode="checkpoint",
        log_c2=None,
    ):
        """Direct differentiable NN output -> BK -> Filon. No amplitude detachment."""
        from dataclasses import replace

        from nlo_torch.bk.differentiable import solve_bk_differentiable

        from .backend import objective

        self._validate(N0)
        c = self.config
        mc, default_seed = c.configurations[0]
        bk = replace(c.bk, MCINTPOINTS=mc if samples is None else samples)
        import time

        def sync():
            if profile and self.r.is_cuda:
                torch.cuda.synchronize(self.r.device)

        with fp64_sampling_scope():
            sync()
            started = time.perf_counter()
            flow = solve_bk_differentiable(
                self.r,
                N0,
                bk,
                c.maxy,
                default_seed if seed is None else seed,
                method="adaptive",
                replay=replay,
                backward_mode=backward_mode,
                log_c2=log_c2,
            )
            self.last_coupling_binding = dict(
                evaluated_c2=flow.evaluated_c2,
                adaptation_c2=flow.replay.adaptation_c2,
                explicit_replay=replay is not None,
                nominal_config_c2=bk.C2,
            )
            sync()
            bk_done = time.perf_counter()
            states = flow.N
            if target_rapidities is not None:
                indices = rapidity_indices(flow.y, target_rapidities)
                states = states.index_select(0, indices)
            obj = objective(self)
            spectrum = obj.spectra(states)
            sync()
            if profile:
                self.last_evaluation_timing = dict(
                    bk_forward_s=bk_done - started, filon_s=time.perf_counter() - bk_done
                )
            return flow, spectrum

    def refine(self, N0, *, resume=None):
        self._validate(N0)
        from .backend import refine

        try:
            with fp64_sampling_scope():
                return refine(self, N0, resume=resume)
        except BaseException as exc:
            import json
            import time
            import traceback

            root = Path(self.config.output)
            root.mkdir(parents=True, exist_ok=True)
            record = json.dumps(
                dict(status="failed", error=str(exc), traceback=traceback.format_exc()),
                indent=2,
            ) + chr(10)
            archive = root / "failures"
            archive.mkdir(exist_ok=True)
            (archive / f"{time.time_ns()}.json").write_text(record)
            (root / "failure.json").write_text(record)
            raise


def rapidity_indices(y, targets):
    """Locate existing output slices; never change the adaptive/output schedule."""
    desired = y.new_tensor(tuple(targets))
    distances = (desired[:, None] - y[None, :]).abs()
    error, indices = distances.min(1)
    tolerance = 64 * torch.finfo(y.dtype).eps * desired.abs().clamp_min(1)
    if bool((error > tolerance).any()):
        raise ValueError("A target rapidity is absent from the original output grid")
    return indices
