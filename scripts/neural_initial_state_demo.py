"""Acceptance-gated FP64 network -> true BK -> Filon/NLO DIS backward.

One backward demonstration and validation only: no optimizer, model training or
HERA data fitting. The final output bias provides one independent DOF per r node.
"""
import argparse
import json
from pathlib import Path

import torch
from torch import nn

from nlo_torch import BKConfig,solve_bk_differentiable
from nlo_torch.dis.config import DISConfig,DISOrder,Quark,QuarkType
from nlo_torch.dis.differentiable import make_dis_replay,structure_function_differentiable
from nlo_torch.numerics.momentum_differentiable import make_filon_plan,fourier_bessel_differentiable
from nlo_torch.bk.autograd_kernels import BACKWARD_VERSION


def required_case_files():
    required=['benchmark_31_y02_mc512.json','benchmark_101_y1_mc2048.json']
    required += [f'benchmark_{n}_y{y}_mc{mc}.json' for n,y in ((31,'0.2'),(101,'1')) for mc in (100000,500000)]
    required += [f'large_571_y{y}_mc{mc}.json' for y in (2,4,10) for mc in (2048,100000,500000)]
    return required


def acceptance_gate(root):
    missing=[]
    for name in required_case_files():
        path=root/'results'/name
        if not path.exists():
            missing.append(dict(file=name,status='missing'))
            continue
        data=json.loads(path.read_text())
        if data.get('status')!='passed' or len(data.get('directions',[]))!=6:
            missing.append(dict(file=name,status=data.get('status')))
        elif not data.get('current_backend_recheck',{}).get('passed',False) or data['current_backend_recheck']['version']!=BACKWARD_VERSION:
            missing.append(dict(file=name,status='awaiting_final_backend_recheck'))
    return missing


def run(output):
    root=Path(__file__).resolve().parents[1]
    missing=acceptance_gate(root)
    if missing:
        print(json.dumps(dict(status='gated',pending=missing),indent=2))
        return 2
    torch.manual_seed(22)
    r=torch.logspace(-6,3,31,device='cuda',dtype=torch.float64)
    prior=.8*(-torch.expm1(-.04*r*r*torch.log(1/(.241*r)+torch.e)))
    base_logits=torch.logit(prior)
    latent=torch.randn(8,device=r.device,dtype=r.dtype)
    network=nn.Sequential(nn.Linear(8,64,device=r.device,dtype=r.dtype),nn.Tanh(),
                          nn.Linear(64,r.numel(),device=r.device,dtype=r.dtype))
    logc=nn.Parameter(r.new_tensor(0.))
    initial=lambda:torch.sigmoid(base_logits+.02*network(latent))
    config=BKConfig(RPOINTS=30,MCINTPOINTS=2048,SHARED_TRAIN_POINTS=512,SHARED_TRAIN_ROUNDS=1)
    n0=initial()
    n0.retain_grad()
    flow=solve_bk_differentiable(r,n0,config,.2,22,method='adaptive',log_c2=logc)
    q2,xbj=r.new_tensor(1.),r.new_tensor(.009)
    dis=DISConfig(order=DISOrder.NLO,maxr=10.,maxeval=128,quarks=(Quark(QuarkType.C),))
    dis_plan=make_dis_replay(flow,q2,xbj,dis,quadrature_points=12,batch_size=64)
    k=r.new_tensor([.1,1.,10.])
    filon_plan=make_filon_plan(r,k) # Production defaults: 8192 panels, order 24, degree 5.
    def loss(result):
        cross,_=structure_function_differentiable(result,q2,xbj,replay=dis_plan)
        transform=fourier_bessel_differentiable(r,result.N[-1],k,plan=filon_plan)
        return cross.value+.001*torch.log1p(transform.square()).sum()
    value=loss(flow)
    value.backward()
    parameters=list(network.named_parameters())+[('log_C2',logc)]
    record=dict(status='running',loss=value.item(),nodes=r.numel(),independent_output_bias=network[-1].bias.numel(),
                initial_gradient_finite=bool(torch.isfinite(n0.grad).all()),parameters=[],directions=[])
    for name,p in parameters:
        assert p.dtype is torch.float64 and p.grad is not None
        assert p.grad.dtype is torch.float64 and bool(torch.isfinite(p.grad).all())
        assert bool((p.grad!=0).any()),f'{name} received a zero gradient tensor'
        record['parameters'].append(dict(name=name,shape=list(p.shape),dtype=str(p.dtype),
                    norm=p.grad.norm().item(),nonzero=int((p.grad!=0).sum()),elements=p.numel()))
    baselines=[p.detach().clone() for _,p in parameters]
    gradients=[p.grad.detach().clone() for _,p in parameters]
    for direction_index in range(3):
        directions=[torch.randn_like(p) for _,p in parameters]
        norm=torch.sqrt(sum(d.square().sum() for d in directions))
        directions=[d/norm for d in directions]
        ad=sum((g*d).sum() for g,d in zip(gradients,directions)).item()
        estimates=[]
        for eps in (1e-4,5e-5):
            with torch.no_grad():
                values=[]
                for sign in (1,-1):
                    for (_,p),base,d in zip(parameters,baselines,directions):
                        p.copy_(base+sign*eps*d)
                    trial=solve_bk_differentiable(r,initial(),config,.2,22,replay=flow.replay,log_c2=logc)
                    values.append(loss(trial).item())
                for (_,p),base in zip(parameters,baselines):
                    p.copy_(base)
            fd=(values[0]-values[1])/(2*eps)
            error=abs(ad-fd)
            estimates.append(dict(eps=eps,fd=fd,abs_error=error,relative_error=error/max(abs(ad),abs(fd),1e-10),
                                  passed=error<=1e-8+5e-4*abs(ad)))
        record['directions'].append(dict(index=direction_index,analytic=ad,estimates=estimates))
    record['status']='passed' if all(e['passed'] for d in record['directions'] for e in d['estimates']) else 'failed'
    Path(output).write_text(json.dumps(record,indent=2)+'\n')
    torch.save(dict(bk=flow.replay,dis=dis_plan),Path(output).with_suffix('.replay.pt'))
    print(json.dumps(record,indent=2))
    return 0 if record['status']=='passed' else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default='results/neural_initial_state_demo.json')
    parser.add_argument('--gate-status',action='store_true')
    args=parser.parse_args()
    if args.gate_status:
        pending=acceptance_gate(Path(__file__).resolve().parents[1])
        print(json.dumps(dict(ready=not pending,pending=pending),indent=2))
    else:
        raise SystemExit(run(args.output))
