"""Auditable full-trajectory timing, production parity and FD direction checks.

Example: PYTHONPATH=src python scripts/benchmark_gradients.py --nodes 571 --maxy 10 --samples 500000
Each result is written immediately; exceptions produce a failed JSON record.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
import traceback

import torch

from nlo_torch.bk.config import BKConfig
from nlo_torch.bk.differentiable import solve_bk_differentiable, rk2_step
from nlo_torch.bk.evolution import _evolution_interpolators
from nlo_torch.bk.autograd_kernels import modules, BACKWARD_VERSION
from nlo_torch.custom_kernels.bk.k1.extension import k1_fixed_integrals64_cuda
from nlo_torch.custom_kernels.bk.k2_kf.extension import bk_nlo_shared_estimates64_cuda


def production_replay(r,n,config,plan):
    history=[n]
    for step in plan.steps:
        def rhs(value):
            ns,ss=_evolution_interpolators(value,r,config)
            one=k1_fixed_integrals64_cuda(r[1:],ns,r,config,
                    radial_order=plan.radial_order,angular_order=plan.angular_order)
            two=bk_nlo_shared_estimates64_cuda(r[1:],r,ss,plan.epochs[step.epoch].prepared,config)[0]
            return torch.cat((n.new_zeros(1),one+two))
        if plan.method=='fixed':
            n=rk2_step(n,step.h,rhs)
        else:
            n=rk2_step(rk2_step(n,step.h/2,rhs),step.h/2,rhs)
        if step.output:
            n=n.clamp(0,1) if config.FORCE_POSITIVE_N else n
            history.append(n)
    return torch.stack(history)


def run(args):
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(20261211)
    modules()
    r=torch.logspace(-6,3,args.nodes,device='cuda',dtype=torch.float64)
    n=getattr(args,'amplitude_scale',.8)*(-torch.expm1(-.04*r*r*torch.log(1/(.241*r)+torch.e)))
    n.requires_grad_()
    c=BKConfig(RPOINTS=args.nodes-1,MCINTPOINTS=args.samples,
               SHARED_TRAIN_POINTS=args.train_points,SHARED_TRAIN_ROUNDS=args.train_rounds)
    weights=torch.cos(r.log())
    if getattr(args,'loss','relative')=='relative':
        weights=weights/n.detach().clamp_min(1e-7)
    # Warm all production extension loading before measurements.
    warm=solve_bk_differentiable(r,n.detach(),replace(c,MCINTPOINTS=16,SHARED_TRAIN_ROUNDS=0),0.001,args.seed,
                    radial_order=args.radial_order,angular_order=args.angular_order)
    with torch.no_grad():
        production_replay(r,n.detach(),replace(c,MCINTPOINTS=16,SHARED_TRAIN_ROUNDS=0),warm.replay)
    del warm
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    result=solve_bk_differentiable(r,n,c,args.maxy,args.seed,method=args.method,
            step_size=args.step if args.method=='fixed' else None,
            radial_order=args.radial_order,angular_order=args.angular_order,
            progress_callback=lambda s: print('accepted output',s.y+s.h,'last h',s.h,flush=True) if s.output else None)
    torch.cuda.synchronize()
    forward=time.perf_counter()-start
    loss=(result.N[-1]*weights).sum()
    start=time.perf_counter()
    loss.backward()
    torch.cuda.synchronize()
    backward=time.perf_counter()-start
    grad=n.grad.detach().clone()
    peak=torch.cuda.max_memory_allocated()
    reserved=torch.cuda.max_memory_reserved()
    record=dict(status='running',backward_version=BACKWARD_VERSION,nodes=args.nodes,maxy=args.maxy,samples=args.samples,
            method=args.method,seed=args.seed,loss=getattr(args,'loss','relative'),amplitude_scale=getattr(args,'amplitude_scale',.8),device=torch.cuda.get_device_name(),torch=torch.__version__,
            forward_s=forward,backward_s=backward,peak_allocated_bytes=peak,peak_reserved_bytes=reserved,
            finite_gradient=bool(torch.isfinite(grad).all()),
            gradient_norm=grad.norm().item(),accepted_steps=len(result.replay.steps),
            rejected_steps=result.replay.rejected,replay=result.replay.metadata(),directions=[])
    output=Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    def save():
        output.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    save()
    torch.save(result.replay,output.with_suffix('.replay.pt'))
    torch.save(dict(r=r.cpu(),y=result.y.cpu(),N=result.N.detach().cpu(),gradient=grad.cpu()),output.with_suffix('.trajectory.pt'))
    print(json.dumps({k:record[k] for k in ('nodes','maxy','samples','forward_s','backward_s','peak_allocated_bytes')}),flush=True)
    with torch.no_grad():
        start=time.perf_counter()
        production=production_replay(r,n.detach(),c,result.replay)
        torch.cuda.synchronize()
        record['production_forward_replay_s']=time.perf_counter()-start
        record['trajectory_max_abs']=(production-result.N).abs().max().item()
        record['trajectory_max_relative']=((production-result.N).abs()/production.abs().clamp_min(1e-14)).max().item()
    save()
    generator=torch.Generator(device=r.device).manual_seed(314159)
    scale=n.detach()*(1-n.detach())
    directions=[]
    for i in range(3):
        directions.append((f'random_{i}',scale*torch.randn(n.shape,generator=generator,device=r.device,dtype=n.dtype)))
    for radius in (1e-3,1.,100.):
        d=torch.zeros_like(n)
        index=(r.log()-r.new_tensor(radius).log()).abs().argmin()
        d[index]=scale[index]
        directions.append((f'local_r_{r[index].item():.6g}',d))
    for name,d in directions[:args.directions]:
        ad=(grad*d).sum().item()
        estimates=[]
        for eps in args.eps:
            with torch.no_grad():
                plus=solve_bk_differentiable(r,n+eps*d,c,args.maxy,args.seed,replay=result.replay)
                minus=solve_bk_differentiable(r,n-eps*d,c,args.maxy,args.seed,replay=result.replay)
                fd=((plus.N[-1]*weights).sum()-(minus.N[-1]*weights).sum()).item()/(2*eps)
            err=abs(ad-fd)
            estimates.append(dict(eps=eps,fd=fd,abs_error=err,relative_error=err/max(abs(ad),abs(fd),1e-10),
                passed=err<=args.atol+args.rtol*abs(ad)))
        record['directions'].append(dict(name=name,analytic=ad,estimates=estimates))
        save()
        print(name,ad,estimates,flush=True)
    record['status']='passed' if (record['finite_gradient'] and record['trajectory_max_abs']<1e-12
             and all(e['passed'] for d in record['directions'] for e in d['estimates'])) else 'failed'
    if args.directions==0:
        record['status']='timed_only'
    save()
    return record


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--nodes',type=int,default=31)
    p.add_argument('--maxy',type=float,default=.2)
    p.add_argument('--samples',type=int,default=512)
    p.add_argument('--seed',type=int,default=22)
    p.add_argument('--method',choices=['fixed','adaptive'],default='fixed')
    p.add_argument('--loss',choices=['relative','bounded'],default='relative')
    p.add_argument('--amplitude-scale',type=float,default=.8)
    p.add_argument('--step',type=float,default=.1)
    p.add_argument('--train-points',type=int,default=8192)
    p.add_argument('--train-rounds',type=int,default=3)
    p.add_argument('--radial-order',type=int,default=8)
    p.add_argument('--angular-order',type=int,default=24)
    p.add_argument('--directions',type=int,default=6)
    p.add_argument('--eps',type=float,nargs='+',default=[1e-4,5e-5])
    p.add_argument('--rtol',type=float,default=5e-4)
    p.add_argument('--atol',type=float,default=2e-6)
    p.add_argument('--output',default='results/benchmark.json')
    args=p.parse_args()
    try:
        result=run(args)
    except Exception as exc:
        Path(args.output).write_text(json.dumps(dict(status='failed',error=str(exc),traceback=traceback.format_exc()),indent=2)+'\n')
        raise
    if result['status']!='passed':
        raise SystemExit(1)
