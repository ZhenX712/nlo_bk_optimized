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

    def __init__(self, k, *, window=(2.0, 11.0), rapidities=(2.0, 4.0), margin=0.0):
        super().__init__()
        if k.dtype != torch.float64 or k.ndim != 1 or len(k) < 2:
            raise ValueError("An FP64 momentum vector is required")
        if not bool(torch.isfinite(k).all() and (k > 0).all() and (k.diff() > 0).all()):
            raise ValueError("Momenta must be finite, positive and increasing")
        if len(window) != 2 or not 0 < window[0] < window[1]:
            raise ValueError("A finite positive ordered window is required")
        if not all(math.isfinite(v) for v in window):
            raise ValueError("Finite window required")
        if len(rapidities) != 2 or not 0 < rapidities[0] < rapidities[1]:
            raise ValueError("Two ordered positive rapidities required")
        if not all(math.isfinite(v) for v in rapidities):
            raise ValueError("Finite rapidities required")
        if not math.isfinite(margin) or margin < 0:
            raise ValueError("A finite nonnegative normalized margin is required")
        mask = (k >= window[0]) & (k <= window[1])
        if not bool(mask.any()):
            raise ValueError("No grid points in the declared window")
        self.register_buffer("k", k)
        self.register_buffer("mask", mask)
        self.register_buffer("scale", (0.01 / (1 + (k / 2).square()).square()).clamp_min(1e-9))
        self.window = tuple(float(v) for v in window)
        self.rapidities = tuple(float(v) for v in rapidities)
        self.margin = float(margin)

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
        residual = self.margin - normalized[self.mask]
        loss = focused(residual)
        with torch.no_grad():
            metrics = dict(
                loss=loss.detach(),
                violations=(residual > 0).sum(),
                maximum_violation=residual.relu().max(),
                minimum_difference=difference[self.mask].min(),
                minimum_normalized_difference=normalized[self.mask].min(),
                integral_violation=torch.trapezoid(residual.relu(), self.k[self.mask].log()),
                checked_points=self.mask.sum(),
                margin=self.margin,
                window=self.window,
                required_order="S(k,4) >= S(k,2)"
                if self.rapidities == (2.0, 4.0)
                else "later spectrum >= earlier spectrum",
                experimental=True,
            )
        return CrossRapidityResult(loss, difference, normalized, residual, metrics)
