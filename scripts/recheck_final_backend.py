"""Recheck stored acceptance with the final implementation, without new FD walks.

Require the exact same trajectory and compare the entire initial-grid gradient.
Re-evaluate *every* recorded FD inequality with the new analytic gradient. This
is stronger than repeating a single direction after the discrete-adjoint change.
"""
import argparse
import json
from pathlib import Path
import time

import torch

from nlo_torch.bk.autograd_kernels import BACKWARD_VERSION
from nlo_torch.bk.differentiable import solve_bk_differentiable
from scripts.neural_initial_state_demo import required_case_files


def recheck(path):
    record=json.loads(path.read_text())
    if record.get('status') not in {'passed','failed'} or len(record.get('directions',[]))!=6:
        print('PENDING accepted FD',path.name,record.get('status'),flush=True)
        return False
    if record.get('current_backend_recheck',{}).get('version')==BACKWARD_VERSION and record['current_backend_recheck'].get('passed'):
        print('KEEP checked',path.name,flush=True)
        return True
    if record.get('backward_version')==BACKWARD_VERSION and record['status']=='passed':
        # The primary benchmark already ran this exact backend, saved its full
        # initial-grid gradient and compared its trajectory to production. No
        # implementation change justifies repeating that costly backward.
        accepted=all(e['passed'] for d in record['directions'] for e in d['estimates'])
        record['current_backend_recheck']=dict(version=BACKWARD_VERSION,
                passed=record['finite_gradient'] and record['trajectory_max_abs']==0 and accepted,
                source='current backend executed in primary benchmark',
                trajectory_bitwise_identical=record['trajectory_max_abs']==0,
                full_grid_gradient_finite=record['finite_gradient'],
                all_recorded_FD_checks_pass=accepted,
                forward_s=record['forward_s'],backward_s=record['backward_s'],
                peak_allocated_bytes=record['peak_allocated_bytes'])
        path.write_text(json.dumps(record,indent=2)+'\n')
        print('PRIMARY_CURRENT',path.name,record['current_backend_recheck'],flush=True)
        return record['current_backend_recheck']['passed']
    plan=torch.load(path.with_suffix('.replay.pt'),weights_only=False).to('cuda')
    saved=torch.load(path.with_suffix('.trajectory.pt'),weights_only=False,map_location='cpu')
    r=saved['r'].cuda()
    initial=saved['N'][0].cuda().requires_grad_()
    weights=torch.cos(r.log())
    if record.get('loss','relative')=='relative':
        weights=weights/initial.detach().clamp_min(1e-7)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    result=solve_bk_differentiable(r,initial,plan.config,plan.maxy,plan.seed,replay=plan)
    torch.cuda.synchronize()
    forward=time.perf_counter()-start
    start=time.perf_counter()
    (result.N[-1]*weights).sum().backward()
    torch.cuda.synchronize()
    backward=time.perf_counter()-start
    current=initial.grad.detach()
    old=saved['gradient'].cuda()
    delta=current-old
    exact=torch.equal(result.N.detach().cpu(),saved['N'])
    gradient_close=bool((delta.abs()<=1e-7+1e-9*old.abs()).all())
    generator=torch.Generator(device=r.device).manual_seed(314159)
    scale=initial.detach()*(1-initial.detach())
    directions=[scale*torch.randn(initial.shape,generator=generator,device=r.device,dtype=r.dtype) for _ in range(3)]
    for radius in (1e-3,1.,100.):
        d=torch.zeros_like(initial)
        i=(r.log()-r.new_tensor(radius).log()).abs().argmin()
        d[i]=scale[i]
        directions.append(d)
    finite=bool(torch.isfinite(current).all())
    accepted=True
    for datum,d in zip(record['directions'],directions):
        ad=(current*d).sum().item()
        checks=[]
        for estimate in datum['estimates']:
            error=abs(ad-estimate['fd'])
            passed=error<=2e-6+5e-4*abs(ad)
            accepted=accepted and passed
            checks.append(dict(eps=estimate['eps'],abs_error=error,
                    relative_error=error/max(abs(ad),abs(estimate['fd']),1e-10),passed=passed))
        datum['analytic_final_backend']=ad
        datum['final_backend_estimates']=checks
    record['current_backend_recheck']=dict(version=BACKWARD_VERSION,
            passed=exact and gradient_close and finite and accepted,
            trajectory_bitwise_identical=exact,full_grid_gradient_finite=finite,
            gradient_vector_matches=gradient_close,
            gradient_change_max_abs=delta.abs().max().item(),
            gradient_change_relative_norm=(delta.norm()/old.norm().clamp_min(1e-30)).item(),
            all_recorded_FD_checks_pass=accepted,forward_replay_s=forward,
            backward_s=backward,peak_allocated_bytes=torch.cuda.max_memory_allocated())
    path.write_text(json.dumps(record,indent=2)+'\n')
    torch.save(dict(r=r.cpu(),y=result.y.cpu(),N=result.N.detach().cpu(),gradient=current.cpu()),
               path.with_suffix('.final_trajectory.pt'))
    print(path.name,record['current_backend_recheck'],flush=True)
    return record['current_backend_recheck']['passed']


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--only',nargs='*')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    successes=[]
    for name in (args.only or required_case_files()):
        path=root/'results'/name
        if not path.exists():
            print('PENDING missing',name,flush=True)
            successes.append(False)
            continue
        successes.append(recheck(path))
    raise SystemExit(0 if all(successes) else 2)
