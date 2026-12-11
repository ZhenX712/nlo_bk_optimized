"""Experimental branch diagnostics, never used by the production solver.

UV masks come from the existing CUDA cut_diagnostics interface. All five trial
RHS stages of each accepted adaptive step are archived (the full-step midpoint
has zero adjoint weight). Masks are packed losslessly on CPU, streamed per stage.
"""
from functools import cache
from pathlib import Path
import math
import numpy as np
import torch
from .autograd_kernels import modules, _coefficients, _physics, k1
from .config import RunningCouplingNLO, RunningCouplingLO, ResummationCoupling
from .differentiable import derivative_components
from .evolution import _evolution_interpolators
from nlo_torch.numerics.interpolation import LogLogSpline, NaturalCubicSpline, MIN_LOG_VALUE
from nlo_torch.custom_kernels.bk.k1.extension import _native_rule
from nlo_torch.custom_kernels.extension import load_cuda_extension

@cache
def diagnostic_modules():
    root=Path(__file__).resolve().parents[1]/'custom_kernels/bk'
    return (load_cuda_extension('nlo_frozen_k1_diagnostic64',root/'k1/frozen_mask64.cu'),
            load_cuda_extension('nlo_frozen_uv_diagnostic64',root/'k2_kf/frozen_mask64.cu'))

def shared_args(config,r):
    return (config.RC_NLO is RunningCouplingNLO.PARENT_NLO,False,config.NF,config.NC,
            config.SYMMETRIZE_Z_Z2_INTEGRATION,*_physics(config,r.new_tensor(math.log(config.C2)),config.C2))

@torch.no_grad()
def masks_for_state(r,n,config,prepared,chunk=48):
    spline=_evolution_interpolators(n,r,config)[1]
    rows=[]
    for start in range(1,r.numel(),chunk):
        mask,uncut=modules()[1].cut_diagnostics(r[start:start+chunk],prepared,*_coefficients(spline),*shared_args(config,r))
        rows.append(mask.cpu().numpy())
        del mask,uncut
    masks=np.concatenate(rows)
    return np.packbits(masks.reshape(-1)),masks.shape

def unpack(record,device):
    packed=record['packed'].numpy()
    return torch.from_numpy(np.unpackbits(packed,count=math.prod(record['shape'])).reshape(record['shape']).astype(bool)).to(device)

def frozen_splines(n,baseline,config):
    bn=torch.where(baseline>1,torch.ones_like(baseline),baseline)
    ns=torch.where(baseline>1,torch.ones_like(n),n)
    bs=torch.where(baseline>1,torch.zeros_like(baseline),1-baseline)
    ss=torch.where(baseline>1,torch.zeros_like(n),1-n)
    if config.FORCE_POSITIVE_N:
        ns=torch.where(baseline<0,torch.zeros_like(n),ns);bn=bn.clamp_min(0)
        ss=torch.where(baseline<0,torch.ones_like(n),ss);bs=bs.clamp_max(1)
    out=[]
    for v,b in ((ns,bn),(ss,bs)):
        active=b>0
        if bool(((v<=0)&active).any()):
            raise FloatingPointError('Frozen positive-log branch crossed log domain; smaller FD epsilon required')
        logs=torch.where(active,torch.where(active,v,1.).log(),v.new_tensor(MIN_LOG_VALUE))
        out.append(logs)
    return out

def diagnostic_rhs(r,n,config,prepared,record,*,freeze_other=False,nr=8,na=24):
    baseline=record['N'].to(r.device)
    ns,ss=_evolution_interpolators(n,r,config)
    if freeze_other:
        ln,ls=frozen_splines(n,baseline,config)
        def spline(logs):
            obj=LogLogSpline.__new__(LogLogSpline)
            obj._spline=NaturalCubicSpline(r.log(),logs)
            return obj
        ns,ss=spline(ln),spline(ls)
        bn=_evolution_interpolators(baseline,r,config)[0]
        one=diagnostic_modules()[0].integrals(r[1:],r,*_coefficients(ns),*_native_rule(r.device,nr,na),
              config.NC,config.NF,config.MINR,config.KSUB,*_physics(config,r.new_tensor(math.log(config.C2)),config.C2),
              config.RC_LO is RunningCouplingLO.PARENT_LO,config.RESUM_RC is ResummationCoupling.RESUM_RC_PARENT,
              *_coefficients(bn)[1:])
    else:
        one=k1(r[1:],r,ns,config,radial_order=nr,angular_order=na)
    total=diagnostic_modules()[1].estimate(r[1:],prepared,*_coefficients(ss),*shared_args(config,r),unpack(record,r.device))[0]
    result=torch.cat((n.new_zeros(1),one+total))
    if not bool(torch.isfinite(result).all()): raise FloatingPointError('Nonfinite diagnostic RHS')
    return result

@torch.no_grad()
def capture_stages(r,n,plan,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    index=[];history=[n];preclip=[]
    for i,step in enumerate(plan.steps):
        geo=plan.epochs[step.epoch].prepared
        def stage(value,role,y):
            key=f'{i:04d}_{role}.pt';path=folder/key
            packed,shape=masks_for_state(r,value,plan.config,geo)
            record=dict(N=value.cpu(),packed=torch.from_numpy(packed),shape=shape,step=i,role=role,y=y)
            torch.save(record,path)
            index.append(dict(file=key,step=i,role=role,y=y,cut_count=int(np.unpackbits(packed,count=math.prod(shape)).sum()),
                              N_below_zero=int((value<0).sum()),N_above_one=int((value>1).sum())))
            return derivative_components(r,value,plan.config,geo,radial_order=plan.radial_order,angular_order=plan.angular_order)[3]
        h=step.h
        k=stage(n,'first',step.y)
        if plan.method=='adaptive':
            stage(n+.5*h*k,'error_only_mid',step.y+.5*h)
            half=n+.5*h*stage(n+.25*h*k,'first_mid',step.y+.25*h)
            q=stage(half,'second_start',step.y+.5*h)
            n=half+.5*h*stage(half+.25*h*q,'second_mid',step.y+.75*h)
        else:
            n=n+h*stage(n+.5*h*k,'first_mid',step.y+.5*h)
        preclip.append(n.cpu())
        if step.output:
            n=n.clamp(0,1) if plan.config.FORCE_POSITIVE_N else n
            history.append(n)
        print('captured masks',i+1,'/',len(plan.steps),flush=True)
    torch.save(dict(index=index,preclip=preclip),folder/'index.pt')
    return torch.stack(history),index

@torch.no_grad()
def replay_stages(r,n,plan,folder,*,freeze_other=False):
    folder=Path(folder);meta=torch.load(folder/'index.pt',weights_only=False)
    history=[n];branch_changes=[]
    for i,step in enumerate(plan.steps):
        geo=plan.epochs[step.epoch].prepared
        def stage(value,role):
            record=torch.load(folder/f'{i:04d}_{role}.pt',weights_only=False)
            b=record['N'].to(r.device)
            branch_changes.append(dict(step=i,role=role,input_branch_changes=int(((value>1)!=(b>1)).sum()+((value<0)!=(b<0)).sum()+((value>0)!=(b>0)).sum()+((value<1)!=(b<1)).sum())))
            return diagnostic_rhs(r,value,plan.config,geo,record,freeze_other=freeze_other,nr=plan.radial_order,na=plan.angular_order)
        h=step.h;k=stage(n,'first')
        if plan.method=='adaptive':
            half=n+.5*h*stage(n+.25*h*k,'first_mid')
            q=stage(half,'second_start');n=half+.5*h*stage(half+.25*h*q,'second_mid')
        else:n=n+h*stage(n+.5*h*k,'first_mid')
        if step.output:
            if plan.config.FORCE_POSITIVE_N:
                if freeze_other:
                    b=meta['preclip'][i].to(r.device)
                    n=torch.where(b<0,0.,torch.where(b>1,1.,n))
                else:n=n.clamp(0,1)
            history.append(n)
    return torch.stack(history),branch_changes
