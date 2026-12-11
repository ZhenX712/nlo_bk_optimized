"""Trace exact CUDA UV cut-mask changes on a frozen failed FD trajectory.

This observes production expressions; it never overrides masks or coefficients.
"""
import argparse
import json
from pathlib import Path

import torch

from nlo_torch.bk.autograd_kernels import modules, _physics, _coefficients
from nlo_torch.bk.config import RunningCouplingNLO
from nlo_torch.bk.differentiable import derivative_components
from nlo_torch.bk.evolution import _evolution_interpolators


@torch.no_grad()
def run(stem,eps):
    plan=torch.load(stem+'.replay.pt',weights_only=False)
    saved=torch.load(stem+'.trajectory.pt',weights_only=False)
    r=saved['r'].cuda()
    n=saved['N'][0].cuda()
    c=plan.config
    weights=torch.cos(r.log())/n.clamp_min(1e-7)
    gen=torch.Generator(device=r.device).manual_seed(314159)
    d=n*(1-n)*torch.randn(n.shape,generator=gen,device=r.device,dtype=r.dtype)
    plus,minus=n+eps*d,n-eps*d
    records=[]
    logc=r.new_tensor(__import__('math').log(c.C2))
    args=(c.RC_NLO is RunningCouplingNLO.PARENT_NLO,False,c.NF,c.NC,
          c.SYMMETRIZE_Z_Z2_INTEGRATION,*_physics(c,logc))
    def pair(p,m,geometry,y):
        ap=derivative_components(r,p,c,geometry,radial_order=plan.radial_order,angular_order=plan.angular_order)
        am=derivative_components(r,m,c,geometry,radial_order=plan.radial_order,angular_order=plan.angular_order)
        def diag(n):
            _,s=_evolution_interpolators(n,r,c)
            return modules()[1].cut_diagnostics(r[1:],geometry,*_coefficients(s),*args)
        mp,up=diag(p)
        mm,um=diag(m)
        # Exact product-rule split of Fp*maskp-Fm*maskm:
        # mean(mask)*delta(F) + mean(F)*delta(mask).
        jump=-(mp.to(r.dtype)-mm.to(r.dtype))*(up+um)/2/(2*eps)
        sym=.5 if c.SYMMETRIZE_Z_Z2_INTEGRATION else 1.
        if not c.SYMMETRIZE_Z_Z2_INTEGRATION:
            jump[...,1]=0
        jump_rows=jump.sum((1,2,3))*sym
        loss_jump=(jump_rows*weights[1:]).sum().item()
        record=dict(y=y,changed_cut_masks=int((mp!=mm).sum()),
            cut_jump_in_weighted_rhs=loss_jump,
            fd_rhs_components=[((a-b)*weights).sum().item()/(2*eps) for a,b in zip(ap,am)],
            state_direction_norm=((p-m)/(2*eps)).norm().item(),
            differing_state_cap_branches=int(((p>1)!=(m>1)).sum()))
        records.append(record)
        print(json.dumps(record),flush=True)
        return ap[3],am[3]
    for step in plan.steps:
        geometry=plan.epochs[step.epoch].prepared
        if plan.method!='fixed':
            raise NotImplementedError('diagnostic currently traces fixed midpoint RK2')
        kp,km=pair(plus,minus,geometry,step.y)
        lp,lm=pair(plus+.5*step.h*kp,minus+.5*step.h*km,geometry,step.y+.5*step.h)
        plus,minus=plus+step.h*lp,minus+step.h*lm
        if step.output:
            plus,minus=plus.clamp(0,1),minus.clamp(0,1)
    result=dict(eps=eps,records=records,fd_final_relative_loss=((plus-minus)*weights).sum().item()/(2*eps),
                fd_final_bounded_loss=((plus-minus)*torch.cos(r.log())).sum().item()/(2*eps))
    Path(stem+'.cut_diagnostics.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stem')
    p.add_argument('--eps',type=float,default=1e-4)
    args=p.parse_args()
    run(args.stem,args.eps)
