"""Small FP64 PyTorch reference using the *production* nodes and prepared geometry.

No adaptive integration is substituted here. This path deliberately favors clarity
over speed and is not intended for production-sized backward graphs.
"""
from functools import cache
import math
from pathlib import Path
import re

import torch

from nlo_torch.bk.config import RunningCouplingLO, RunningCouplingNLO, ResummationCoupling
from nlo_torch.coupling import ACTIVE_NF_SCALES
from nlo_torch.custom_kernels.bk.k1.extension import _native_rule


@cache
def _bessel_arrays(name):
    source = (Path(__file__).resolve().parents[1]/'custom_kernels/bk/k1/kernel.cu').read_text()
    body = source.split(f'__device__ double pytorch_bessel_{name}(')[1].split('\n}\n')[0]
    return {key: [float(x.strip()) for x in data.split(',') if x.strip()]
            for key, data in re.findall(r'constexpr double (\w+)\[\] = \{(.*?)\};', body, re.S)}


def _poly(x, coefficients):
    value = torch.zeros_like(x)
    for coefficient in coefficients:
        value = value*x+coefficient
    return value


def _cheb(x, coefficients):
    b0, b1, b2 = x*0+coefficients[0], x*0, x*0
    for coefficient in coefficients[1:]:
        b2, b1 = b1, b0
        b0 = x*b1-b2+coefficient
    return (b0-b2)/2


def bessel1(x, modified=False):
    """Differentiate the actual Cephes polynomial/rational approximation."""
    arrays = _bessel_arrays('i1' if modified else 'j1')
    result = torch.empty_like(x)
    small = x <= (8 if modified else 5)
    v = x[small]
    if modified:
        result[small] = v.exp()*v*_cheb(v/2-2, arrays['A'])
        v = x[~small]
        result[~small] = v.exp()*_cheb(32/v-2, arrays['B'])/v.sqrt()
    else:
        result[small] = (_poly(v*v, arrays['RP'])/_poly(v*v, arrays['RQ'])*v
                         *(v*v-1.46819706421238932572e1)*(v*v-4.92184563216946036703e1))
        v = x[~small]
        z = (5/v)**2
        result[~small] = ((_poly(z, arrays['PP'])/_poly(z, arrays['PQ'])*(v-2.35619449019234492885).cos()
                         -5/v*(_poly(z, arrays['QP'])/_poly(z, arrays['QQ']))
                         *(v-2.35619449019234492885).sin())*0.79788456080286535588/v.sqrt())
    return result


def alpha(logr, config, logc):
    logq2 = math.log(4)+logc-2*logr
    if config.ACTIVE_NF and config.NF >= 3:
        l0, *lambdas = ACTIVE_NF_SCALES
        branches = [1/(((33-2*nf)/(12*math.pi))*torch.log(logq2.exp()/lam**2+l0))
                    for nf, lam in zip((3,4,5), lambdas)]
        charm = torch.sigmoid((logq2/2-math.log(1.4))/.25)
        bottom = torch.sigmoid((logq2/2-math.log(4.18))/.25)
        return (1-bottom)*((1-charm)*branches[0]+charm*branches[1])+bottom*branches[2]
    if config.NF > 3:
        q2 = logq2.exp()
        nf = torch.where(q2<1.3**2, q2.new_tensor(3.), torch.where(q2<4.5**2,q2.new_tensor(4.),q2.new_tensor(5.)))
        lam = torch.where(nf==3,q2.new_tensor(.146159),torch.where(nf==4,q2.new_tensor(.122944),q2.new_tensor(.0904389)))
        arg = q2/lam.square()
        value = 4*math.pi/((11-2*nf/3)*arg.log())
        return torch.where((arg<1)|(value>1),1.,value)
    right = 5*(logq2-math.log(config.LambdaQCD**2))
    return 1/(((11*config.NC-2*config.NF)/(12*math.pi))*.2
              *torch.logaddexp(right, right.new_tensor(10*math.log(2.5))))


def _n(distance, grid, spline):
    value = spline(distance.clamp(grid[0],grid[-1]))
    value = torch.where(torch.isfinite(value), value, 0.)
    return torch.where(distance<grid[0],0.,torch.where(distance>grid[-1],1.,value)).clamp_max(1)


def k1_reference(parents, grid, spline, config, log_c2=None, radial_order=8, angular_order=24):
    logc = grid.new_tensor(math.log(config.C2)) if log_c2 is None else log_c2
    rn, rw, an, aw = _native_rule(grid.device, radial_order, angular_order)
    logs = grid.log()
    half = (logs[1:]-logs[:-1])/2
    centre = (logs[1:]+logs[:-1])/2
    z = (centre[:,None]+half[:,None]*rn).exp()[:,:,None]
    v = (an+1)/2
    theta = math.pi*v.square()
    weight = half[:,None,None]*rw[None,:,None]*aw*math.pi*v*2*z.square()
    rows = []
    for r in parents:
        xs = (r-z).square()+4*r*z*(theta/2).sin().square()
        invalid = (xs<1e-40)|(z<1e-20)|(r<1e-20)
        x = torch.where(invalid,1.,xs.sqrt())
        zz = torch.where(invalid,1.,z).expand_as(x)
        nx, ny, nr = _n(x,grid,spline),_n(zz,grid,spline),_n(r,grid,spline)
        ar, ax, ay = alpha(r.log(),config,logc),alpha(x.log(),config,logc),alpha(zz.log(),config,logc)
        if config.RESUM_RC is ResummationCoupling.RESUM_RC_PARENT:
            resum = ar
        else:
            resum = torch.where(torch.minimum(x,zz)<=r,torch.where(x<=zz,ax,ay),ar)
        first = r*r/(x*x*zz*zz)
        if config.RC_LO is RunningCouplingLO.PARENT_LO:
            lo = config.NC*ar/(2*math.pi**2)*(r/(x*zz)).square()
        else:
            lo = config.NC/(2*math.pi**2)*ar*(first+(ay/ax-1)/zz.square()+(ax/ay-1)/x.square())
        lo = torch.where(torch.isfinite(lo)&~invalid,lo,0.)
        arg = 4*(x/r).log()*(zz/r).log()
        t2 = resum*config.NC/math.pi*arg.abs()
        # The removable t=0 limit is constant along log(C2).
        t = torch.where(t2>0,t2,1.).sqrt()
        bessel = torch.empty_like(t)
        mask = arg>=0
        bessel[mask] = bessel1(t[mask]*2)
        bessel[~mask] = bessel1(t[~mask]*2,True)
        dl = torch.where(t2==0,1.,bessel/t)
        dl = torch.where(r>1.01*config.MINR,dl,1.)
        minimum = torch.minimum(x,zz)
        abar = resum*config.NC/math.pi
        sl = (-abar*(11/12)*(config.KSUB*(r/minimum).square()).log().abs()).exp()
        expansion = -abar*(11/12)*(2*(math.sqrt(config.KSUB)*r/minimum).log()).abs()
        single = ar*config.NC/(2*math.pi**2)*(r/(x*zz)).square()
        finite = single*ar*config.NC/(4*math.pi)*(67/9-math.pi**2/3-10/9*config.NF/config.NC)
        integrand = (dl*sl*lo-single*expansion+finite)*(nx+ny-nr-nx*ny)
        rows.append((torch.where(invalid|~torch.isfinite(dl),0.,integrand)*weight).sum())
    return torch.stack(rows)


def _log_s(x,spline):
    s = spline._spline
    result = s(x.clamp(s.x[0],s.x[-1]))
    return torch.where(x<s.x[0],0.,torch.where(x>s.x[-1],-torch.inf,result))


def exp_difference(a,b):
    # Do not evaluate (-inf)-(-inf) on an inactive branch.
    finite = torch.isfinite(a)&torch.isfinite(b)
    aa, bb = torch.where(finite,a,0.),torch.where(finite,b,0.)
    high = aa>=bb
    left = torch.where(high,aa,bb)
    right = torch.where(high,bb,aa)
    value = torch.where(high,-1.,1.)*left.exp()*torch.expm1(right-left)
    return torch.where(finite,value,a.exp()-b.exp())


def k2_kf_reference(parents, prepared, spline, config, log_c2=None):
    logc = parents.new_tensor(math.log(config.C2)) if log_c2 is None else log_c2
    rows2, rowsf = [], []
    for r in parents:
        v = prepared
        s = [_log_s(r.log()+v[...,i],spline) for i in range(5)]
        e = [x.exp() for x in s]
        dipole = e[0]*exp_difference(s[1],s[4]+s[3])
        swap = e[2]*exp_difference(s[3],s[4]+s[1])
        cut = (v[...,10].abs()/r.pow(4)>1e10)&(dipole.abs()<1e-10)
        cuts = (v[...,11].abs()/r.pow(4)>1e10)&(swap.abs()<1e-10)
        k2 = torch.where(cut,0.,v[...,6]*dipole)
        k2s = torch.where(cuts,0.,v[...,7]*swap)
        kf = -v[...,8]*e[1]*exp_difference(s[2],s[0])
        kfs = -v[...,9]*e[3]*exp_difference(s[0],s[2])
        lr = r.log() if config.RC_NLO is RunningCouplingNLO.PARENT_NLO else r.log()+v[...,5]
        scale = (alpha(lr,config,logc)*config.NC).square()/(8*math.pi**4)
        if config.SYMMETRIZE_Z_Z2_INTEGRATION:
            k2,kf = .5*(k2+k2s),.5*(kf+kfs)
        a,b = (k2*scale).mean(0),(kf*scale).mean(0)
        rows2.append(torch.where(torch.isfinite(a),a,0.).mean())
        rowsf.append(torch.where(torch.isfinite(b),b,0.).mean())
    a,b = torch.stack(rows2),torch.stack(rowsf)
    return a+b,a,b
