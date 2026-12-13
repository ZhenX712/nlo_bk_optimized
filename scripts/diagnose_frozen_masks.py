"""Experimental all-stage decomposition of a saved failed BK direction check."""
import argparse,json,time,traceback
from pathlib import Path
import torch
from nlo_torch.bk.differentiable import solve_bk_differentiable
from nlo_torch.bk.frozen_mask_diagnostics import capture_stages,replay_stages

def run(stem,output,eps,direction='auto',prefix_observer=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    record=dict(experimental=True,status='running',source=str(stem),eps=[],unchanged_tolerance=dict(atol=2e-6,rtol=5e-4))
    def save(): (output/'decomposition.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    save();start=time.perf_counter();torch.set_default_dtype(torch.float64)
    plan=torch.load(str(stem)+'.replay.pt',weights_only=False).to('cuda')
    data=torch.load(str(stem)+'.trajectory.pt',weights_only=False)
    r=data['r'].cuda();n=data['N'][0].cuda().requires_grad_()
    weights=torch.cos(r.log())/n.detach().clamp_min(1e-7)
    scale=n.detach()*(1-n.detach())
    if direction=='auto':
        checked=json.loads(Path(str(stem)+'.json').read_text())
        candidates=checked.get('directions',[])
        failed=[row for row in candidates if not all(e['passed'] for e in row['estimates'])]
        candidates=failed or candidates
        direction=max(candidates,key=lambda row:max(e['abs_error']/(2e-6+5e-4*abs(row['analytic'])) for e in row['estimates']))['name'] if candidates else 'random_0'
    if direction.startswith('random_'):
        generator=torch.Generator(device='cuda').manual_seed(314159)
        for _ in range(int(direction.rsplit('_',1)[1])+1):
            d=scale*torch.randn(n.shape,generator=generator,device='cuda',dtype=n.dtype)
    elif direction.startswith('local_r_'):
        radius=float(direction.removeprefix('local_r_'))
        i=(r.log()-r.new_tensor(radius).log()).abs().argmin()
        d=torch.zeros_like(n);d[i]=scale[i]
    else:raise ValueError('Unknown acceptance direction '+direction)
    record['direction']=direction
    flow=solve_bk_differentiable(r,n,plan.config,plan.maxy,plan.seed,replay=plan)
    grad,=torch.autograd.grad((flow.N[-1]*weights).sum(),n)
    analytic=float(grad@d)
    if prefix_observer is not None:prefix_observer.baseline(plan,r,n,d,weights,flow.N)
    torch.save(dict(r=r.cpu(),N0=n.detach().cpu(),gradient=grad.cpu(),direction=d.cpu(),y=flow.y.cpu(),N=flow.N.detach().cpu()),output/'baseline.pt')
    record.update(analytic=analytic,accepted_steps=len(plan.steps),method=plan.method,analytic_s=time.perf_counter()-start);save()
    folder=output/'stage_masks'
    if not (folder/'index.pt').exists():
        baseline,index=capture_stages(r,n.detach(),plan,folder)
        record['capture_max_abs']=float((baseline-flow.N.detach()).abs().max())
    else:index=torch.load(folder/'index.pt',weights_only=False)['index']
    record.update(stage_count=len(index),stage_roles=list(sorted({x['role'] for x in index})),stages=index);save()
    with torch.no_grad():
        for mode in ('uv','all'):
            check,_=replay_stages(r,n.detach(),plan,folder,freeze_other=mode=='all')
            record['baseline_frozen_'+mode+'_max_abs']=float((check-flow.N.detach()).abs().max());save()
        for h in eps:
            times={};derivatives={};branches={}
            for mode in ('dynamic','uv','all'):
                begin=time.perf_counter();values=[]
                for sign in (1,-1):
                    trial=n.detach()+sign*h*d
                    if mode=='dynamic':
                        result=solve_bk_differentiable(r,trial,plan.config,plan.maxy,plan.seed,replay=plan).N
                    else:
                        result,changes=replay_stages(r,trial,plan,folder,freeze_other=mode=='all')
                        branches[mode+str(sign)]=sum(x['input_branch_changes'] for x in changes)
                    if prefix_observer is not None:prefix_observer.sample(mode,h,sign,result)
                    values.append(result[-1])
                derivatives[mode]=float(((values[0]-values[1])*weights).sum()/(2*h))
                times[mode]=time.perf_counter()-begin
                print('FD',h,mode,derivatives[mode],flush=True)
            uv=derivatives['dynamic']-derivatives['uv'];other=derivatives['uv']-derivatives['all'];residual=derivatives['all']-analytic
            item=dict(eps=h,fd=derivatives,UV_branch_effect=uv,other_branch_effect=other,frozen_branch_FD_minus_VJP=residual,
                decomposition_closure=(derivatives['dynamic']-analytic)-(uv+other+residual),stage_input_branch_changes=branches,seconds=times,
                dynamic_pass=abs(derivatives['dynamic']-analytic)<=2e-6+5e-4*abs(analytic),
                frozen_pass=abs(residual)<=2e-6+5e-4*abs(analytic))
            record['eps'].append(item);save()
    record.update(status='complete',total_s=time.perf_counter()-start,
      limitations='Frozen branches diagnose the same discrete formula, not a replacement physical forward. Remaining FD residual contains truncation and FP64 cancellation; nonfinite returned RHS is rejected. Original per-sample nonfinite conventions and algebraically equivalent exp_difference subbranches remain unchanged.')
    save()
    if prefix_observer is not None:prefix_observer.finish()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stem',required=True);p.add_argument('--output',required=True);p.add_argument('--eps',nargs='+',type=float,default=[1e-4,5e-5]);a=p.parse_args()
    try:run(a.stem,a.output,a.eps)
    except Exception:
        Path(a.output).mkdir(parents=True,exist_ok=True)
        (Path(a.output)/'failure.txt').write_text(traceback.format_exc());raise
