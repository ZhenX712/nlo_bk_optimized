"""Original residuals plus a separately certified local log-slope diagnostic."""

import torch


def focused(x, topk=32):
    p = x.reshape(-1).relu()
    return p.max().square() + p.topk(min(topk, p.numel())).values.square().mean()


def residuals(s, k, floor=1e-12, margin=1e-4):
    if s.dtype != torch.float64 or k.dtype != torch.float64:
        raise ValueError("Spectra, grids and gradients must use FP64")
    scale = (0.01 / (1 + (k / 2).square()).square()).clamp_min(1e-9)
    den = k.log().diff() * ((scale[:-1] + scale[1:]) / 2).clamp_min(1e-8)
    return (floor - s) / scale, s.diff(dim=-1) / den + margin


def slope_anomaly(s, k):
    if s.dtype != torch.float64 or k.dtype != torch.float64:
        raise ValueError("Slope diagnostics require FP64 spectra and momenta")
    # Positive-only log. Nonpositive inputs have no logarithm in this objective.
    good = (s > 0) & torch.isfinite(s)
    logs = torch.where(good, s, torch.ones_like(s)).log()
    alpha = -logs.diff(dim=-1) / k.log().diff()
    centres = (k.log()[:-1] + k.log()[1:]) / 2
    # Third divided difference annihilates every quadratic trend of effective
    # slope, including smooth physical curvature on nonuniform log-k grids.
    v = alpha
    x = centres
    for _ in range(3):
        v = v.diff(dim=-1) / x.diff()
        x = (x[:-1] + x[1:]) / 2
    # Convert to dimensionless local variation rather than reward a power law.
    width = centres[3:] - centres[:-3]
    v = v * width**3
    valid = good.unfold(-1, 5, 1).all(-1)
    return v, valid


def restoration_terms(
    s,
    k,
    *,
    objective="auto",
    floor=1e-12,
    margin=1e-4,
    rapidity_indices=None,
    smooth_support=None,
    smooth_floor=None,
    strict_support=None,
    positivity_support=None,
):
    pos, strict = residuals(s, k, floor, margin)
    if positivity_support is not None:
        if positivity_support.shape != pos.shape or positivity_support.dtype != torch.bool:
            raise ValueError("Positivity support must match the audited residual grid")
        eligible_pos = torch.where(positivity_support, pos, 0.0)
    else:
        eligible_pos = pos
    per = torch.stack([focused(x) for x in eligible_pos])
    if objective == "auto":
        objective = "positivity" if bool((pos.detach() > 0).any()) else "strict"
        if objective == "strict" and not bool((strict.detach() > 0).any()):
            objective = "smoothness"
    if objective == "positivity":
        selected = per
    elif objective == "strict":
        if strict_support is not None and (
            strict_support.shape != strict.shape or strict_support.dtype != torch.bool
        ):
            raise ValueError("Strict-decrease support must match the audited residual grid")
        js = list(range(len(s))) if rapidity_indices is None else list(rapidity_indices)
        selected = torch.stack(
            [
                focused(
                    strict[j]
                    if strict_support is None
                    else torch.where(strict_support[j], strict[j], 0.0)
                )
                for j in js
            ]
        )
    elif objective == "smoothness":
        high, valid = slope_anomaly(s, k)
        if smooth_support is None or smooth_floor is None:
            raise ValueError(
                "Smoothness requires independently confirmed support and error envelope"
            )
        if smooth_support.shape != high.shape or smooth_floor.shape != high.shape:
            raise ValueError("Smoothness certificate does not match spectrum shape")
        if (
            smooth_support.dtype != torch.bool
            or smooth_floor.dtype != torch.float64
            or not bool(torch.isfinite(smooth_floor).all() & (smooth_floor >= 0).all())
        ):
            raise ValueError(
                "Smoothness certificate requires a boolean mask and finite FP64 errors"
            )
        if bool((smooth_support & ~valid).any()):
            raise ValueError("Certified smoothness support includes a nonpositive spectrum")
        penalty = torch.where(smooth_support, (high.abs() - smooth_floor).relu(), 0.0)
        selected = torch.stack([focused(x) for x in penalty])
    else:
        raise ValueError(f"Unknown objective {objective}")
    return selected.sum() + selected.max(), dict(
        objective=objective, positive=pos, strict=strict, per=per
    )


def smoothness_evidence(
    spectra, k, *, radial_converged, rapidity_converged, integration_resolved, significance=4.0
):
    """Require independent MC/seed/integration samples AND discretization evidence.

    Caller supplies positive convergence masks derived from independent radial
    and rapidity runs. Absent evidence returns no training support.
    """
    if spectra.ndim != 3 or len(spectra) < 4:
        raise ValueError("Require independent spectra [configuration, y, k]")
    v, valid = slope_anomaly(spectra, k)
    envelope = (v - v.median(0).values).abs().amax(0)
    good = (spectra > 0) & torch.isfinite(spectra)
    logs = torch.where(good, spectra, torch.ones_like(spectra)).log().abs()
    # Conservative propagated floating-point error of the five-value stencil.
    # This is a numerical exclusion, not a physical smoothness threshold.
    numerical = (
        64
        * 216
        * torch.finfo(spectra.dtype).eps
        * logs.unfold(-1, 5, 1).amax(-1).clamp_min(1)
        / k.log().diff().min()
    )
    envelope = torch.maximum(envelope, numerical.amax(0))
    support = valid.all(0) & ((v > 0).all(0) | (v < 0).all(0))
    for mask in (radial_converged, rapidity_converged, integration_resolved):
        if mask is None:
            support &= False
        else:
            if mask.shape != support.shape or mask.dtype != torch.bool:
                raise ValueError("Invalid convergence mask")
            support &= mask
    support &= v.abs().amin(0) > significance * envelope
    return dict(
        support=support,
        error=envelope,
        highpass=v,
        valid=valid,
        experimental=True,
        significance=significance,
    )


def classify_spectra(spectra, k, *, floor=1e-12, margin=1e-4):
    """Compare independent methods, budgets and seeds before creating targets."""
    pos, strict = residuals(spectra, k, floor, margin)

    def group(x):
        yes = (x > 0).all(0)
        no = (x <= 0).all(0)
        return dict(restore=yes, protect=no, uncertain=~(yes | no))

    return dict(positivity=group(pos), strict=group(strict))
