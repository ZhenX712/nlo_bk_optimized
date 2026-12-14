"""One real adaptive BK trajectory, selected Filon slices, one combined backward."""

import math
import time
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from .api import RefinerConfig, SpectralRefiner, rapidity_indices
from .backend import objective
from .objectives import focused, residuals

TARGET_RAPIDITIES = (2.0, 4.0, 6.0, 8.0, 10.0)


@dataclass
class BKSpectralLossResult:
    positivity_loss: torch.Tensor
    monotonicity_loss: torch.Tensor
    total_loss: torch.Tensor
    spectra: torch.Tensor
    rapidities: torch.Tensor
    indices: torch.Tensor
    metrics: dict[str, torch.Tensor]
    per_rapidity_positivity: torch.Tensor
    per_rapidity_monotonicity: torch.Tensor
    flow: object
    timing: dict[str, float]


class DifferentiableBKSpectralLoss(torch.nn.Module):
    """FP64 constraint on selected rapidities, with reusable Filon geometry.

    Default constraints/normalization/focused penalty are the archived formal ones.
    No optimizer, initial-state constraints, audits or HERA calculation run here.
    Pass the existing formal Filon plan to avoid any setup I/O. If omitted, the
    checkout's original plan factory/cache is reused (taper [600,850], 2*pi).
    The full internal BK output schedule is retained, including during replay.
    """

    def __init__(
        self,
        r,
        k,
        bk_config,
        *,
        C2=None,
        plan=None,
        target_rapidities=TARGET_RAPIDITIES,
        seed=7,
        cache_dir=Path(".cache/bk_spectral_loss"),
        profile=False,
        backward_mode="checkpoint",
    ):
        super().__init__()
        targets = tuple(float(y) for y in target_rapidities)
        if not targets or any(not math.isfinite(y) or y <= 0 for y in targets):
            raise ValueError("Finite positive target rapidities required")
        if any(b <= a for a, b in zip(targets, targets[1:])):
            raise ValueError("Target rapidities must be distinct and increasing")
        self.register_buffer("r", r)
        self.register_buffer("k", k)
        self.targets, self.seed, self.profile = targets, int(seed), bool(profile)
        if backward_mode not in {"checkpoint", "stage_cache"}:
            raise ValueError("backward_mode must be checkpoint or stage_cache")
        self.backward_mode = backward_mode
        self.bk_config = replace(bk_config, C2=self._fixed_c2(bk_config.C2 if C2 is None else C2))
        self.physics = dict(
            constraints=dict(positive_floor=1e-12, monotonicity_margin=1e-4),
            fourier=dict(taper=[600.0, 850.0]),
        )
        config = RefinerConfig(
            Path(cache_dir), self.physics, self.bk_config, maxy=targets[-1], updates=0
        )
        self._api = SpectralRefiner(r, k, config, plan=plan)
        # Geometry is initialized once, outside forward and its timing/graph.
        objective(self._api)
        self.plan = self._api.plan

    @staticmethod
    def _fixed_c2(value):
        if torch.is_tensor(value):
            if value.requires_grad or value.ndim or value.dtype != torch.float64:
                raise ValueError("C2 must be a fixed FP64 scalar; use log_c2 for training")
            value = value.item()
        value = float(value)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("C2 must be finite and positive")
        return value

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        if hasattr(self, "plan"):
            if self.r.dtype != torch.float64 or self.k.dtype != torch.float64:
                raise ValueError("This layer and all gradients require FP64")
            self.plan = self.plan.to(self.r.device)
            self._api.r, self._api.k, self._api.plan = self.r, self.k, self.plan
        return self

    def forward(self, N0, C2=None, *, replay=None, log_c2=None):
        """Pass a live scalar ``log_c2`` for coupling gradients, or a fixed C2.

        Fresh calls adapt their sampling at the current coupling. Explicit replay
        freezes the baseline sampling/steps while differentiating the coupling.
        """
        if C2 is not None and log_c2 is not None:
            raise ValueError("Specify either fixed C2 or trainable log_c2, not both")
        if C2 is not None:
            self._api.config.bk = replace(self.bk_config, C2=self._fixed_c2(C2))
        else:
            self._api.config.bk = self.bk_config
        flow, spectra = self._api.evaluate(
            N0,
            replay=replay,
            seed=self.seed,
            samples=self.bk_config.MCINTPOINTS,
            target_rapidities=self.targets,
            profile=self.profile,
            backward_mode=self.backward_mode,
            log_c2=log_c2,
        )
        indices = rapidity_indices(flow.y, self.targets)
        if self.profile and N0.is_cuda:
            torch.cuda.synchronize(N0.device)
        started = time.perf_counter()
        pos, mono = residuals(spectra, self.k)
        per_pos = torch.stack([focused(v) for v in pos])
        per_mono = torch.stack([focused(v) for v in mono])
        # Sum of independently focused slices plus the worst slice; no grid mean.
        positivity = per_pos.sum() + per_pos.max()
        monotonicity = per_mono.sum() + per_mono.max()
        total = positivity + monotonicity
        with torch.no_grad():
            difference = spectra.diff(dim=-1)
            metrics = dict(
                negative_count=(spectra < 0).sum(-1),
                floor_violations=(pos > 0).sum(-1),
                positivity_max=pos.relu().amax(-1),
                strict_violations=(mono > 0).sum(-1),
                monotonicity_max=mono.relu().amax(-1),
                rising_intervals=(difference > 0).sum(-1),
                flat_intervals=(difference == 0).sum(-1),
                minimum=spectra.amin(-1),
            )
        timing = {}
        if self.profile:
            if N0.is_cuda:
                torch.cuda.synchronize(N0.device)
            timing = dict(self._api.last_evaluation_timing, loss_s=time.perf_counter() - started)
        return BKSpectralLossResult(
            positivity,
            monotonicity,
            total,
            spectra,
            flow.y.index_select(0, indices),
            indices,
            metrics,
            per_pos,
            per_mono,
            flow,
            timing,
        )
