"""Measure each requested large case, then validate all horizons on shared replays.

All acceptance directions have nonzero support. Failed checks remain in the JSON.
Intermediate `timed_only` records are explicitly not gradient acceptance results.
"""
from argparse import Namespace
from dataclasses import replace
import argparse
import json
from pathlib import Path
import time

import torch

from scripts.benchmark_gradients import run
from nlo_torch.bk.differentiable import solve_bk_differentiable
from nlo_torch.bk.autograd_kernels import BACKWARD_VERSION
from scripts.benchmark_gradients import production_replay


def validate_horizons(samples,eps):
    stems=[Path(f'results/large_571_y{y}_mc{samples}') for y in (2,4,10)]
    records=[json.loads(s.with_suffix('.json').read_text()) for s in stems]
    plans=[torch.load(s.with_suffix('.replay.pt'),weights_only=False) for s in stems]
    data=[torch.load(s.with_suffix('.trajectory.pt'),weights_only=False) for s in stems]
    full=plans[-1]
    r=data[-1]['r'].cuda()
    n=data[-1]['N'][0].cuda()
    weights=torch.cos(r.log())/n.clamp_min(1e-7)
    indices=[int((data[-1]['y']-y).abs().argmin()) for y in (2,4,10)]
    for i,(p,t,index) in enumerate(zip(plans,data,indices)):
        # Reuse a prefix only after checking both the accepted steps and baseline
        # trajectory, so finite differences test precisely the intended flow.
        prefix=full.steps[:len(p.steps)]
        # A separately requested Y=4 ends at exactly 4, while repeated 0.2 output
        # additions in Y=10 can reach 4+1 ulp. Never compare FD on different h.
        # Recheck a canonical prefix with its exact stored h before sharing FD.
        assert len(prefix)==len(p.steps)
        assert all(abs(a.y-b.y)<1e-13 and abs(a.h-b.h)<1e-13 and a.epoch==b.epoch and a.output==b.output
                   for a,b in zip(p.steps,prefix)), 'step sequences differ materially; separate FD is required'
        for e,g in p.epochs.items():
            assert torch.equal(g.edges,full.epochs[e].edges)
            assert torch.equal(g.prepared,full.epochs[e].prepared)
        if (p.steps==prefix and torch.equal(t['N'],data[-1]['N'][:index+1])
                and records[i].get('backward_version')==BACKWARD_VERSION):
            print('EXACT_CURRENT_PREFIX',samples,p.maxy,flush=True)
            continue
        canonical=replace(full,maxy=p.maxy,steps=prefix,
                epochs={e:full.epochs[e] for e in {s.epoch for s in prefix}})
        initial=n.detach().requires_grad_()
        torch.cuda.synchronize()
        start=time.perf_counter()
        checked=solve_bk_differentiable(r,initial,p.config,p.maxy,p.seed,replay=canonical)
        torch.cuda.synchronize()
        forward=time.perf_counter()-start
        start=time.perf_counter()
        (checked.N[-1]*weights).sum().backward()
        torch.cuda.synchronize()
        backward=time.perf_counter()-start
        delta=(checked.N.detach().cpu()-t['N']).abs().max().item()
        assert delta<1e-12, 'canonicalization changed the trajectory materially'
        assert torch.equal(checked.N.detach().cpu(),data[-1]['N'][:index+1])
        records[i]['canonical_recheck']=dict(forward_replay_s=forward,backward_s=backward,
                trajectory_change_max_abs=delta,
                gradient_change_max_abs=(initial.grad.cpu()-t['gradient']).abs().max().item(),
                backward_version=BACKWARD_VERSION)
        records[i].setdefault('measurement_replay',records[i]['replay'])
        records[i]['replay']=canonical.metadata()
        with torch.no_grad():
            prod=production_replay(r,n,p.config,canonical)
            records[i]['trajectory_max_abs']=(prod-checked.N).abs().max().item()
        plans[i]=canonical
        data[i]=dict(r=r.cpu(),y=checked.y.cpu(),N=checked.N.detach().cpu(),gradient=initial.grad.cpu())
        torch.save(canonical,stems[i].with_suffix('.replay.pt'))
        torch.save(data[i],stems[i].with_suffix('.trajectory.pt'))
        stems[i].with_suffix('.json').write_text(json.dumps(records[i],indent=2)+'\n')
        print('CANONICAL_RECHECK',samples,p.maxy,records[i]['canonical_recheck'],flush=True)
    generator=torch.Generator(device=r.device).manual_seed(314159)
    scale=n*(1-n)
    directions=[(f'random_{i}',scale*torch.randn(n.shape,generator=generator,device=r.device,dtype=r.dtype)) for i in range(3)]
    for radius in (1e-3,1.,100.):
        d=torch.zeros_like(n)
        i=(r.log()-r.new_tensor(radius).log()).abs().argmin()
        d[i]=scale[i]
        directions.append((f'local_r_{r[i].item():.6g}',d))
    for record in records:
        record['directions']=[]
    for name,d in directions:
        assert d.norm().item()>0,'a zero perturbation cannot validate a gradient'
        values=[[] for _ in records]
        for step in eps:
            with torch.no_grad():
                plus=solve_bk_differentiable(r,n+step*d,full.config,10.,full.seed,replay=full)
                minus=solve_bk_differentiable(r,n-step*d,full.config,10.,full.seed,replay=full)
            for i,index in enumerate(indices):
                # Difference before contraction reduces subtraction roundoff of
                # two large scalar losses, without changing the discrete flow.
                fd=((plus.N[index]-minus.N[index])*weights).sum().item()/(2*step)
                ad=(data[i]['gradient'].cuda()*d).sum().item()
                err=abs(ad-fd)
                values[i].append(dict(eps=step,fd=fd,abs_error=err,
                    relative_error=err/max(abs(ad),abs(fd),1e-10),
                    passed=err<=2e-6+5e-4*abs(ad)))
        for i,(record,stem) in enumerate(zip(records,stems)):
            ad=(data[i]['gradient'].cuda()*d).sum().item()
            record['directions'].append(dict(name=name,analytic=ad,norm=d.norm().item(),estimates=values[i]))
            record['status']='validating'
            stem.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')
            print('FD',samples,record['maxy'],name,ad,values[i],flush=True)
    for record,stem in zip(records,stems):
        record['status']='passed' if (record['finite_gradient'] and record['trajectory_max_abs']<1e-12
               and all(e['passed'] for d in record['directions'] for e in d['estimates'])) else 'failed'
        stem.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')
        print('FINAL',samples,record['maxy'],record['status'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--samples',nargs='+',type=int,default=[2048,100000,500000])
    p.add_argument('--eps',nargs='+',type=float,default=[2e-5])
    p.add_argument('--timing-only',action='store_true')
    p.add_argument('--validate-only',action='store_true')
    args=p.parse_args()
    for samples in args.samples:
        if not args.validate_only:
            for y in (2,4,10):
                output=Path(f'results/large_571_y{y}_mc{samples}.json')
                if output.exists() and json.loads(output.read_text()).get('status') in {'timed_only','validating','passed','failed'}:
                    print('KEEP existing measurement',output,flush=True)
                    continue
                options=Namespace(nodes=571,maxy=float(y),samples=samples,seed=22,method='adaptive',step=.1,
                    train_points=8192,train_rounds=3,radial_order=8,angular_order=24,directions=0,
                    eps=args.eps,rtol=5e-4,atol=2e-6,loss='relative',amplitude_scale=.8,output=str(output))
                print('MEASURE',samples,y,flush=True)
                run(options)
        if not args.timing_only:
            validate_horizons(samples,args.eps)
