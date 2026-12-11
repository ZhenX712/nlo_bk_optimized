"""Predeclared adjacent-epsilon check after diagnosing UV cut crossings.

Never changes kernels, masks, tolerances, nodes, weights, accepted h, or primary
results. Writes a separate result and requires BOTH epsilons and their agreement.
"""
import argparse
import json
from pathlib import Path

import torch

from nlo_torch.bk.differentiable import solve_bk_differentiable


def run(samples,direction_index,eps,output):
    stems=[Path(f'results/large_571_y{y}_mc{samples}') for y in (2,4,10)]
    plans=[torch.load(s.with_suffix('.replay.pt'),weights_only=False) for s in stems]
    data=[torch.load(s.with_suffix('.trajectory.pt'),weights_only=False,map_location='cpu') for s in stems]
    full=plans[-1]
    for p in plans:
        assert p.steps==full.steps[:len(p.steps)],'use canonical identical step prefixes'
    r=data[-1]['r'].cuda()
    n=data[-1]['N'][0].cuda()
    weights=torch.cos(r.log())/n.clamp_min(1e-7)
    generator=torch.Generator(device=r.device).manual_seed(314159)
    directions=[n*(1-n)*torch.randn(n.shape,generator=generator,device=r.device,dtype=r.dtype) for _ in range(3)]
    for radius in (1e-3,1.,100.):
        d=torch.zeros_like(n)
        i=(r.log()-r.new_tensor(radius).log()).abs().argmin()
        d[i]=n[i]*(1-n[i])
        directions.append(d)
    d=directions[direction_index]
    indices=[int((data[-1]['y']-y).abs().argmin()) for y in (2,4,10)]
    result=dict(samples=samples,direction_index=direction_index,eps=eps,status='running',
                horizons=[dict(Y=y,analytic=(t['gradient'].cuda()*d).sum().item(),estimates=[]) for y,t in zip((2,4,10),data)])
    path=Path(output)
    path.write_text(json.dumps(result,indent=2)+'\n')
    for h in eps:
        with torch.no_grad():
            plus=solve_bk_differentiable(r,n+h*d,full.config,full.maxy,full.seed,replay=full)
            minus=solve_bk_differentiable(r,n-h*d,full.config,full.maxy,full.seed,replay=full)
        for entry,index in zip(result['horizons'],indices):
            fd=((plus.N[index]-minus.N[index])*weights).sum().item()/(2*h)
            error=abs(fd-entry['analytic'])
            entry['estimates'].append(dict(eps=h,fd=fd,abs_error=error,
                relative_error=error/max(abs(fd),abs(entry['analytic']),1e-10),
                passed=error<=2e-6+5e-4*abs(entry['analytic'])))
            print(samples,direction_index,entry['Y'],entry['estimates'][-1],flush=True)
        path.write_text(json.dumps(result,indent=2)+'\n')
    for entry in result['horizons']:
        spread=max(e['fd'] for e in entry['estimates'])-min(e['fd'] for e in entry['estimates'])
        entry['spread']=spread
        entry['stable']=spread<=2e-6+5e-4*abs(entry['analytic'])
        entry['passed']=entry['stable'] and all(e['passed'] for e in entry['estimates'])
    result['status']='passed' if all(e['passed'] for e in result['horizons']) else 'failed'
    path.write_text(json.dumps(result,indent=2)+'\n')
    print('FINAL',result['status'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--samples',type=int,default=100000)
    p.add_argument('--direction',type=int,default=0)
    p.add_argument('--eps',nargs='+',type=float,default=[1e-6,5e-7])
    p.add_argument('--output',default='results/refinement_mc100000_dir0.json')
    args=p.parse_args()
    run(args.samples,args.direction,args.eps,args.output)
