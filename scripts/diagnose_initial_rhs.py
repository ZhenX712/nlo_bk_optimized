"""Separate exact CUDA UV-mask jumps from smooth FP64 FD error at the IC."""
import argparse
import json
import math
from pathlib import Path

import torch

from nlo_torch.bk.differentiable import derivative_components
from nlo_torch.bk.evolution import _evolution_interpolators
from nlo_torch.bk.autograd_kernels import modules,_coefficients,_physics
from nlo_torch.bk.config import RunningCouplingNLO


def run(stem,eps_values):
    plan=torch.load(stem+'.replay.pt',weights_only=False)
    saved=torch.load(stem+'.trajectory.pt',weights_only=False,map_location='cpu')
    r=saved['r'].cuda()
    n=saved['N'][0].cuda().requires_grad_()
    cfg=plan.config
    geometry=plan.epochs[0].prepared
    weights=torch.cos(r.log())/n.detach().clamp_min(1e-7)
    generator=torch.Generator(device=r.device).manual_seed(314159)
    d=n.detach()*(1-n.detach())*torch.randn(n.shape,generator=generator,device=r.device,dtype=r.dtype)
    values=derivative_components(r,n,cfg,geometry)
    analytic=[]
    for value in values:
        gradient,=torch.autograd.grad((value*weights).sum(),n,retain_graph=True)
        analytic.append((gradient*d).sum().item())
    output=Path(stem+'.initial_rhs_diagnostics.json')
    result=json.loads(output.read_text()) if output.exists() else dict(analytic=analytic,sweeps=[])
    logc=r.new_tensor(math.log(cfg.C2))
    args=(cfg.RC_NLO is RunningCouplingNLO.PARENT_NLO,False,cfg.NF,cfg.NC,
          cfg.SYMMETRIZE_Z_Z2_INTEGRATION,*_physics(cfg,logc,host_c2=cfg.C2))
    for eps in eps_values:
        if any(entry['eps']==eps for entry in result['sweeps']):
            continue
        with torch.no_grad():
            plus=derivative_components(r,n+eps*d,cfg,geometry)
            minus=derivative_components(r,n-eps*d,cfg,geometry)
            fd=[((a-b)*weights).sum().item()/(2*eps) for a,b in zip(plus,minus)]
            sp=_evolution_interpolators(n+eps*d,r,cfg)[1]
            sm=_evolution_interpolators(n-eps*d,r,cfg)[1]
            jumps=[]
            changes=[]
            for start in range(1,r.numel(),32):
                stop=min(start+32,r.numel())
                parents=r[start:stop]
                mp,up=modules()[1].cut_diagnostics(parents,geometry,*_coefficients(sp),*args)
                mm,um=modules()[1].cut_diagnostics(parents,geometry,*_coefficients(sm),*args)
                jump=-(mp.to(r.dtype)-mm.to(r.dtype))*(up+um)/2/(2*eps)
                if not cfg.SYMMETRIZE_Z_Z2_INTEGRATION:
                    jump[...,1]=0
                factor=.5 if cfg.SYMMETRIZE_Z_Z2_INTEGRATION else 1.
                jumps.append(jump.sum((1,2,3))*factor)
                changes.append((mp!=mm).sum((1,2,3)))
                del mp,mm,up,um,jump
            rows=torch.cat(jumps)
            counts=torch.cat(changes)
            weighted=rows*weights[1:]
            jump=weighted.sum().item()
            biggest=weighted.abs().topk(8).indices
            entry=dict(eps=eps,fd=fd,errors=[b-a for a,b in zip(analytic,fd)],
                changed_cut_masks=int(counts.sum()),cut_jump_in_K2_direction=jump,
                K2_smooth_fd=fd[1]-jump,K2_smooth_error=fd[1]-jump-analytic[1],
                largest_jump_rows=[dict(r=r[i+1].item(),jump=weighted[i].item(),cuts=int(counts[i])) for i in biggest])
            result['sweeps'].append(entry)
            output.write_text(json.dumps(result,indent=2)+'\n')
            print(json.dumps(entry),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stem')
    p.add_argument('--eps',nargs='+',type=float,default=[1e-3,1e-4,5e-5,2e-5,1e-5,5e-6])
    args=p.parse_args()
    run(args.stem,args.eps)
