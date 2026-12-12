"""Adapted from dipole_early_shape_study/nonlocal_bk_source_mechanism/diagnose_geometry.py.
Source SHA256 e9dd90af2d91f5cfebf45ab689f2c31d0b59baa3ecea4adff153747ef56d568c.
Exact symmetric product differences. Independent diagnostic only. Fail on
nonfinite terms, and compare reconstructions against production CUDA.
"""

import math

import torch

from nlo_torch.bk.derivatives import _evaluate_loglog
from nlo_torch.bk.gradient_reference import _log_s as logspline
from nlo_torch.bk.gradient_reference import exp_difference as expdiff
from nlo_torch.bk_kernels.k1 import Kernel_lo, _alpha_s
from nlo_torch.custom_kernels.bk.k1.extension import _native_rule


def nlo_point_parts(parent, prepared, splines, cfg, support):
    """Return pointwise DeltaF and exact outer/branch/guard factor split."""
    v = prepared
    lp = parent.log()
    logr = lp + v[:, :5]
    logs = torch.stack([logspline(logr, s) for s in splines])
    S = logs.exp()
    mean = S.mean(0)
    dS = expdiff(logs[1], logs[0])
    coupling = _alpha_s((lp + v[:, 5]).exp(), cfg)
    scale = (coupling * cfg.NC).square() / (8 * math.pi**4)
    # 5 stable groups: K2 outer, K2 branch, guard switch, Kf multiplier, Kf difference.
    roles = torch.zeros((2, 5), device=v.device, dtype=v.dtype)
    groups = torch.zeros((5, len(v)), device=v.device, dtype=v.dtype)
    sub = torch.zeros((7, len(v)), device=v.device, dtype=v.dtype)
    absolute = torch.zeros((2, 2, len(v)), device=v.device, dtype=v.dtype)  # state,K2/Kf,point
    changed_support = torch.zeros((5, 2), device=v.device, dtype=v.dtype)
    inside = (logr >= math.log(support[0])) & (logr <= math.log(support[1]))
    guard_count = torch.zeros((), device=v.device, dtype=v.dtype)
    for outer, end, other, ki, raw in [(0, 1, 3, 6, 10), (2, 3, 1, 7, 11)]:
        E = expdiff(logs[:, :, end], logs[:, :, 4] + logs[:, :, other])
        P = S[:, :, outer] * E
        mask = ~((v[:, raw].abs() / (4 * lp).exp() > 1e10)[None, :] & (P.abs() < 1e-10))
        m = mask.to(v.dtype)
        mbar = m.mean(0)
        dm = m[1] - m[0]
        common = v[:, ki] * scale / 2
        outer_part = dS[:, outer] * E.mean(0)
        end_part = mean[:, outer] * dS[:, end]
        bridge_part = -mean[:, outer] * mean[:, other] * dS[:, 4]
        other_part = -mean[:, outer] * mean[:, 4] * dS[:, other]
        branch = end_part + bridge_part + other_part
        guard = dm * P.mean(0)
        groups[0] += common * mbar * outer_part
        groups[1] += common * mbar * branch
        groups[2] += common * guard
        for target, part in enumerate([outer_part, end_part, bridge_part, other_part]):
            sub[target] += common * mbar * part
        for group, role, part in [
            (0, outer, outer_part),
            (1, end, end_part),
            (1, 4, bridge_part),
            (1, other, other_part),
        ]:
            roles[0 if group < 2 else 1, role] += (
                common * mbar * part if group < 2 else common * part
            ).sum()
            for region in range(2):
                changed_support[group, region] += (common * mbar * part)[
                    inside[:, role] == region
                ].sum()
        changed_support[2, 1] += (common * guard).sum()  # separately accounted guard
        absolute[:, 0] += common[None, :] * m * P
        guard_count += (dm != 0).sum()
    for outer, left, right, ki in [(1, 2, 0, 8), (3, 0, 2, 9)]:
        D = expdiff(logs[:, :, left], logs[:, :, right])
        common = -v[:, ki] * scale / 2
        a = dS[:, outer] * D.mean(0)
        b = mean[:, outer] * (dS[:, left] - dS[:, right])
        groups[3] += common * a
        groups[4] += common * b
        sub[4] += common * a
        sub[5] += common * mean[:, outer] * dS[:, left]
        sub[6] -= common * mean[:, outer] * dS[:, right]
        for group, role, part in [
            (3, outer, a),
            (4, left, mean[:, outer] * dS[:, left]),
            (4, right, -mean[:, outer] * dS[:, right]),
        ]:
            roles[0 if group < 2 else 1, role] += (
                common * mbar * part if group < 2 else common * part
            ).sum()
            for region in range(2):
                changed_support[group, region] += (common * part)[inside[:, role] == region].sum()
        absolute[:, 1] += common[None, :] * S[:, :, outer] * D
    # All geometry cuts and coupling factors are exactly those in shared.cu.
    for tensor in (groups, sub, absolute):
        if not bool(torch.isfinite(tensor).all()):
            raise FloatingPointError("Nonfinite factor response")
    bridge_log_ratio = v[:, 4] - v[:, :4].min(1).values
    bridge_bin = torch.bucketize(bridge_log_ratio, v.new_tensor([math.log(0.1), 0.0]))
    hit = ((logr >= math.log(support[0])) & (logr <= math.log(support[1]))).any(1).long()
    return groups, sub, absolute, bridge_bin, hit, guard_count, changed_support, roles


def nlo_diagnose(parent, prepared, splines, cfg, support):
    roles = parent.new_zeros(2, 5)
    total = prepared.shape[1]
    placements = prepared.shape[0]
    group = torch.zeros(5, device=parent.device, dtype=parent.dtype)
    sub = torch.zeros(7, device=parent.device, dtype=parent.dtype)
    absolute = torch.zeros((2, 2), device=parent.device, dtype=parent.dtype)
    bridge = torch.zeros((5, 3), device=parent.device, dtype=parent.dtype)
    hit = torch.zeros((5, 2), device=parent.device, dtype=parent.dtype)
    l1 = torch.zeros(5, device=parent.device, dtype=parent.dtype)
    guard = torch.zeros((), device=parent.device, dtype=parent.dtype)
    changed_support = torch.zeros((5, 2), device=parent.device, dtype=parent.dtype)
    for placement in range(placements):
        for start in range(0, total, 65536):
            g, s, a, b, h, count, cs, rr = nlo_point_parts(
                parent, prepared[placement, start : start + 65536], splines, cfg, support
            )
            roles += rr
            group += g.sum(1)
            sub += s.sum(1)
            absolute += a.sum(2)
            l1 += g.abs().sum(1)
            guard += count
            changed_support += cs
            for j in range(3):
                bridge[:, j] += g[:, b == j].sum(1)
            for j in range(2):
                hit[:, j] += g[:, h == j].sum(1)
    divisor = total * placements
    return dict(
        roles=(roles / divisor).cpu().numpy(),
        nlo_groups=(group / divisor).cpu().numpy(),
        nlo_subparts=(sub / divisor).cpu().numpy(),
        nlo_absolute=(absolute / divisor).cpu().numpy(),
        bridge_sectors=(bridge / divisor).cpu().numpy(),
        input_hit_sectors=(hit / divisor).cpu().numpy(),
        nlo_group_L1=(l1 / divisor).cpu().numpy(),
        nlo_changed_radius_support=(changed_support / divisor).cpu().numpy(),
        guard_switch_fraction=float(guard / (2 * divisor)),
    )


def k1_diagnose(parent, radial, n_splines, cfg, support, order=(8, 24)):
    x = radial.log()
    rn, rw, an, aw = _native_rule(radial.device, *order)
    half = (x[1:] - x[:-1]) / 2
    center = (x[1:] + x[:-1]) / 2
    z = (center[:, None] + half[:, None] * rn).exp()[:, :, None].expand(-1, -1, len(an)).reshape(-1)
    v = (an + 1) / 2
    theta = (math.pi * v * v)[None, None, :].expand(len(half), len(rn), -1).reshape(-1)
    weights = (
        (
            half[:, None, None] * rw[None, :, None] * aw[None, None, :] * math.pi * v[None, None, :]
        ).reshape(-1)
        * 2
        * z
        * z
    )
    X = ((parent - z).square() + 4 * parent * z * torch.sin(theta / 2).square()).sqrt()
    Y = z
    values = []
    for spline in n_splines:
        values.append(
            torch.stack(
                [
                    _evaluate_loglog(spline, a, radial, 0.0, 1.0).clamp_max(1.0)
                    for a in [X, Y, parent.expand_as(X)]
                ]
            )
        )
    values = torch.stack(values)
    d = values[1] - values[0]
    mean = values.mean(0)
    channels = torch.stack([-d[2], (1 - mean[1]) * d[0], (1 - mean[0]) * d[1]])
    kernel = Kernel_lo(parent, z, theta, cfg)
    alpha = _alpha_s(parent, cfg)
    constant = 67 / 9 - math.pi**2 / 3 - 10 / 9 * cfg.NF / cfg.NC
    finite = (
        alpha.square()
        * cfg.NC**2
        / (8 * math.pi**3)
        * parent.square()
        / (X * Y).square()
        * constant
    )
    kernels = torch.stack([kernel - finite, finite])
    integrand = kernels[:, None, :] * channels[None, :, :] * weights
    absolute = []
    for s in values:
        dipole = s[0] + s[1] - s[2] - s[0] * s[1]
        absolute.append((kernel * dipole * weights).sum())
    ratio = torch.zeros((2, 2, 3), device=parent.device, dtype=parent.dtype)
    changed_support = torch.zeros((2, 3, 2), device=parent.device, dtype=parent.dtype)
    for role, distance in enumerate([parent.expand_as(X), X, Y]):
        inside = (distance >= support[0]) & (distance <= support[1])
        for region in range(2):
            changed_support[:, role, region] = integrand[:, role, inside == region].sum(1)
    for role, distance in enumerate([X, Y]):
        labels = torch.bucketize(
            (distance / parent).log(), parent.new_tensor([math.log(1 / 3), math.log(3)])
        )
        for j in range(3):
            ratio[:, role, j] = integrand[:, role + 1, labels == j].sum(1)
    return dict(
        k1_parts=integrand.sum(2).cpu().numpy(),
        k1_absolute=torch.stack(absolute).cpu().numpy(),
        k1_changed_radius_support=changed_support.cpu().numpy(),
        k1_changed_daughter_ratio=ratio.cpu().numpy(),
    )
