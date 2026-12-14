"""Experimental ordering on existing real BK spectra; no evolution is run here."""

import math
from dataclasses import dataclass

import torch

from .api import rapidity_indices
from .objectives import focused


@dataclass
class CrossRapidityResult:
    loss: torch.Tensor
    difference: torch.Tensor
    normalized_difference: torch.Tensor
    residual: torch.Tensor
    metrics: dict


class CrossRapiditySpectralLoss(torch.nn.Module):
    """Penalize S(k,Y_later) < S(k,Y_earlier) inside a declared window.

    This is an EXPERIMENTAL optimization criterion, not a formal BK condition.
    A zero margin allows equality. Outside the window the gradient is exactly
    zero. Reuse spectra from DifferentiableBKSpectralLoss; never evolve each Y
    separately. Static normalization and focused penalty are the existing ones.
    """

    def __init__(
        self,
        k,
        *,
        window=(2.0, 11.0),
        rapidities=(2.0, 4.0),
        margin=0.0,
        mean_square_weight=0.0,
        relative_gap=0.0,
        support=None,
    ):
        super().__init__()
        if k.dtype != torch.float64 or k.ndim != 1 or len(k) < 2:
            raise ValueError("An FP64 momentum vector is required")
        if not bool(torch.isfinite(k).all() and (k > 0).all() and (k.diff() > 0).all()):
            raise ValueError("Momenta must be finite, positive and increasing")
        if len(window) != 2 or not 0 < window[0] < window[1]:
            raise ValueError("A finite positive ordered window is required")
        if not all(math.isfinite(v) for v in window):
            raise ValueError("Finite window required")
        if len(rapidities) != 2 or not 0 <= rapidities[0] < rapidities[1]:
            raise ValueError("Two ordered nonnegative rapidities required")
        if not all(math.isfinite(v) for v in rapidities):
            raise ValueError("Finite rapidities required")
        if not math.isfinite(margin) or margin < 0:
            raise ValueError("A finite nonnegative normalized margin is required")
        if not math.isfinite(mean_square_weight) or mean_square_weight < 0:
            raise ValueError("Nonnegative finite mean-square weight required")
        if not math.isfinite(relative_gap) or relative_gap < 0:
            raise ValueError("Nonnegative finite relative gap required")
        mask = (k >= window[0]) & (k <= window[1])
        if support is not None:
            if (
                support.shape != k.shape
                or support.dtype != torch.bool
                or support.device != k.device
            ):
                raise ValueError("Support must be a boolean mask on the same momentum grid")
            mask &= support
        if not bool(mask.any()):
            raise ValueError("No grid points in the declared window")
        self.register_buffer("k", k)
        self.register_buffer("mask", mask)
        self.register_buffer("scale", (0.01 / (1 + (k / 2).square()).square()).clamp_min(1e-9))
        self.window = tuple(float(v) for v in window)
        self.rapidities = tuple(float(v) for v in rapidities)
        self.margin = float(margin)
        self.mean_square_weight = float(mean_square_weight)
        self.relative_gap = float(relative_gap)

    def forward(self, spectra, y):
        if any(v.dtype != torch.float64 for v in (spectra, y, self.k, self.scale)):
            raise ValueError("FP64 spectra and rapidities are required")
        if y.ndim != 1 or y.device != self.k.device:
            raise ValueError("Rapidity vector/device does not match the grid")
        if spectra.shape != (len(y), len(self.k)) or spectra.device != self.k.device:
            raise ValueError("Spectral shape/device does not match the registered grid")
        index = rapidity_indices(y, self.rapidities)
        earlier, later = spectra.index_select(0, index).unbind(0)
        difference = later - earlier
        normalized = difference / self.scale
        residual = (self.margin - normalized + self.relative_gap * earlier / self.scale)[self.mask]
        focus = focused(residual)
        mean_square = residual.relu().square().mean()
        loss = focus + self.mean_square_weight * mean_square
        with torch.no_grad():
            bad = torch.zeros_like(self.k)
            bad[self.mask] = (residual > 0).to(self.k.dtype)
            adjacency = (self.mask[:-1] & self.mask[1:]).to(self.k.dtype)
            half = (bad[:-1] + bad[1:]) * 0.5 * adjacency
            metrics = dict(
                loss=loss.detach(),
                focused_loss=focus.detach(),
                mean_square_violation=mean_square.detach(),
                violations=(residual > 0).sum(),
                maximum_violation=residual.relu().max(),
                minimum_difference=difference[self.mask].min(),
                minimum_normalized_difference=normalized[self.mask].min(),
                integral_violation=torch.trapezoid(residual.relu(), self.k[self.mask].log()),
                checked_points=self.mask.sum(),
                violation_width_logk=(half * self.k.log().diff()).sum(),
                violation_width_k=(half * self.k.diff()).sum(),
                margin=self.margin,
                relative_gap=self.relative_gap,
                mean_square_weight=self.mean_square_weight,
                window=self.window,
                required_order=f"S(k,{self.rapidities[1]:g}) >= "
                f"{1 + self.relative_gap:g}*S(k,{self.rapidities[0]:g})",
                experimental=True,
            )
        return CrossRapidityResult(loss, difference, normalized, residual, metrics)
