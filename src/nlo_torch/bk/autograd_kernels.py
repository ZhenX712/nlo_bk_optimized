"""FP64 production forwards with coefficient VJPs; geometry is nondifferentiable."""
from functools import cache
import math
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

from nlo_torch.bk.config import RunningCouplingLO, RunningCouplingNLO, ResummationCoupling
from nlo_torch.coupling import ACTIVE_NF_SCALES
from nlo_torch.custom_kernels.bk.k1.extension import _native_rule, supports_native_k1_config
from nlo_torch.custom_kernels.extension import load_cuda_extension

BACKWARD_VERSION = 'coefficient-vjp-warp2-implicit-spline1-discrete-rk2-adjoint1-host-c2-exact1'


@cache
def modules():
    root = Path(__file__).resolve().parents[1] / 'custom_kernels/bk'
    return (
        load_cuda_extension('nlo_autograd_k1_fp64_v1', root/'k1/autograd64.cu'),
        load_cuda_extension('nlo_autograd_shared_fp64_v1', root/'k2_kf/autograd64.cu'),
    )


def _physics(config, logc, host_c2=None):
    return (
        (11*config.NC-2*config.NF)/(12*math.pi), config.LambdaQCD**2,
        4*(math.exp(float(logc.detach())) if host_c2 is None else host_c2), 10*math.log(2.5),
        config.ACTIVE_NF and config.NF >= 3, *ACTIVE_NF_SCALES,
    )


class _K1(torch.autograd.Function):
    @staticmethod
    def forward(ctx, parents, grid, x, a, b, c, d, logc, config, nr, na, physics):
        rule = _native_rule(parents.device, nr, na)
        args = (config.NC, config.NF, config.MINR, config.KSUB, *physics,
                config.RC_LO is RunningCouplingLO.PARENT_LO,
                config.RESUM_RC is ResummationCoupling.RESUM_RC_PARENT)
        ctx.save_for_backward(parents, grid, x, a, b, c, d, *rule)
        ctx.args = args
        ctx.coupling_grad = logc.requires_grad
        return modules()[0].integrals(parents, grid, x, a, b, c, d, *rule, *args)

    @staticmethod
    @once_differentiable
    def backward(ctx, seed):
        ga, gb, gc, gd, gl = modules()[0].vjp(
            *ctx.saved_tensors, *ctx.args, seed.contiguous(), ctx.coupling_grad)
        return None, None, None, ga, gb, gc, gd, gl, None, None, None, None


class _Shared(torch.autograd.Function):
    @staticmethod
    def forward(ctx, parents, prepared, x, a, b, c, d, logc, config, physics):
        args = (config.RC_NLO is RunningCouplingNLO.PARENT_NLO, False,
                config.NF, config.NC, config.SYMMETRIZE_Z_Z2_INTEGRATION,
                *physics)
        ctx.save_for_backward(parents, prepared, x, a, b, c, d)
        ctx.args = args
        ctx.coupling_grad = logc.requires_grad
        value, _, k2, kf, _ = modules()[1].estimate(parents, prepared, x, a, b, c, d, *args)
        return value, k2, kf

    @staticmethod
    @once_differentiable
    def backward(ctx, total, seed2, seedf):
        ga, gb, gc, gd, gl = modules()[1].vjp(
            *ctx.saved_tensors, *ctx.args, (total+seed2).contiguous(),
            (total+seedf).contiguous(), ctx.coupling_grad)
        return None, None, None, ga, gb, gc, gd, gl, None, None


def _coefficients(spline):
    s = spline._spline
    return tuple(t.contiguous() for t in (s.x, s.a, s.b, s.c, s.d))


def k1(parents, grid, spline, config, log_c2=None, radial_order=8, angular_order=24, *, host_c2=None):
    if not supports_native_k1_config(config):
        raise NotImplementedError('differentiable K1 supports the production native64 configurations')
    logc = grid.new_tensor(math.log(config.C2)) if log_c2 is None else log_c2
    if log_c2 is None:
        host_c2=config.C2
    return _K1.apply(parents.contiguous(), grid.contiguous(), *_coefficients(spline),
                     logc, config, radial_order, angular_order, _physics(config,logc,host_c2))


def k2_kf(parents, prepared, spline, config, log_c2=None, *, host_c2=None):
    if config.RC_NLO not in {RunningCouplingNLO.PARENT_NLO, RunningCouplingNLO.SMALLEST_NLO}:
        raise NotImplementedError('differentiable K2/Kf supports parent and smallest running')
    logc = parents.new_tensor(math.log(config.C2)) if log_c2 is None else log_c2
    if log_c2 is None:
        host_c2=config.C2
    return _Shared.apply(parents.contiguous(), prepared, *_coefficients(spline), logc, config, _physics(config,logc,host_c2))
