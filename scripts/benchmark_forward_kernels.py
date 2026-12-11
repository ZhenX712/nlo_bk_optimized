"""Paired production/autograd forward parity and CUDA event timings."""
import argparse
import json
from pathlib import Path
import statistics

import torch

from nlo_torch.bk.config import BKConfig
from nlo_torch.bk.evolution import _evolution_interpolators
from nlo_torch.bk.shared import SharedNLOState
from nlo_torch.bk import autograd_kernels
from nlo_torch.custom_kernels.bk.k1.extension import k1_fixed_integrals64_cuda
from nlo_torch.custom_kernels.bk.k2_kf.extension import bk_nlo_shared_estimates64_cuda


@torch.no_grad()
def run(samples,repeats,output):
    r=torch.logspace(-6,3,101,device='cuda',dtype=torch.float64)
    n=.8*(-torch.expm1(-.04*r*r*torch.log(1/(.241*r)+torch.e)))
    cfg=BKConfig(C2=2.3,MCINTPOINTS=samples,SHARED_TRAIN_ROUNDS=0)
    ns,ss=_evolution_interpolators(n,r,cfg)
    state=SharedNLOState(seed=22)
    state.ensure_grid(r[1:],r,ss,cfg)
    old1=lambda:k1_fixed_integrals64_cuda(r[1:],ns,r,cfg)
    new1=lambda:autograd_kernels.k1(r[1:],r,ns,cfg)
    old2=lambda:bk_nlo_shared_estimates64_cuda(r[1:],r,ss,state.prepared,cfg)[0]
    new2=lambda:autograd_kernels.k2_kf(r[1:],state.prepared,ss,cfg)[0]
    record=dict(nodes=101,samples=samples,C2=cfg.C2,device=torch.cuda.get_device_name(),
                note='paired CUDA-event observations; other GPU work may run concurrently',kernels={})
    def measure(fn):
        begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        begin.record()
        value=fn()
        end.record();end.synchronize()
        return value,begin.elapsed_time(end)
    for name,old,new in (('K1',old1,new1),('K2_Kf',old2,new2)):
        old();new();torch.cuda.synchronize()
        a,b=[],[]
        equal=True
        for _ in range(repeats):
            x,t=measure(old);a.append(t)
            y,t=measure(new);b.append(t)
            equal=equal and torch.equal(x,y)
        record['kernels'][name]=dict(bitwise_equal=equal,production_ms=a,autograd_ms=b,
                production_median_ms=statistics.median(a),autograd_median_ms=statistics.median(b),
                median_ratio=statistics.median(b)/statistics.median(a))
    Path(output).write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--samples',type=int,default=100000)
    p.add_argument('--repeats',type=int,default=7)
    p.add_argument('--output',default='results/forward_kernel_parity.json')
    args=p.parse_args()
    run(args.samples,args.repeats,args.output)
