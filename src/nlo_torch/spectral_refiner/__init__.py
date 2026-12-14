"""Experimental full-grid spectral restoration through the real differentiable BK solver.

Evaluation retains the input tensor's autograd graph. Optimization freezes the
producer and is a discrete constrained procedure, with no derivative of its QP,
adaptive decisions or candidate acceptance.
"""

from .api import RefinerConfig, RefinerResult, SpectralRefiner, load_initial_state
from .cross_rapidity import CrossRapiditySpectralLoss
from .loss import BKSpectralLossResult, DifferentiableBKSpectralLoss
from .objectives import classify_spectra, restoration_terms, smoothness_evidence

__all__ = [
    "RefinerConfig",
    "RefinerResult",
    "SpectralRefiner",
    "load_initial_state",
    "restoration_terms",
    "classify_spectra",
    "smoothness_evidence",
    "DifferentiableBKSpectralLoss",
    "BKSpectralLossResult",
    "CrossRapiditySpectralLoss",
]
