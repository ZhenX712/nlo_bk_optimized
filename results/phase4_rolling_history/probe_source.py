"""Isolated feasibility probe, no training loop and no accepted checkpoint."""
import json, time, copy
from pathlib import Path
from dataclasses import replace
import torch
import phase4_history_extrapolation as ex
from phase4_history_extrapolation import cont, run, old
folder=Path(__file__).resolve().parent
src=folder.parent / 'phase4_history_extrapolation'
problem,bk,_,_=run.setup()
load=lambda p:torch.load(p,map_location=problem.r.device,weights_only=False)
s=load(src/'final.pt')
b=load(src/'checkpoints/iteration_073.pt')
assert s['accepted'] and s['iteration']==78 and b['iteration']==73
assert ex.identical(b['calibration'],s['calibration'])
assert s['spectral_constraint_config']==b['spectral_constraint_config']==run.constraint_config()
assert s['config']==b['config']
problem.config=copy.deepcopy(s['config'])
problem.model.load_state_dict(s['joint_state'])
problem.model.log_c2.requires_grad_(False)
problem.model.log_sigma0.requires_grad_(False)
assert torch.equal(problem.model(problem.r).detach(),s['N0'])
assert torch.equal(problem.r,s['r']) and torch.equal(bk.k,s['k'])
assert bk.bk_config.MCINTPOINTS==100000
names=[n for n,_ in problem.net.named_parameters()]
d=(ex.state_vector(s['joint_state'],names)-ex.state_vector(b['joint_state'],names))/5
dc=float(s['joint_state']['log_c2']-b['joint_state']['log_c2'])/5
assert d.numel()==15914 and d.dtype==torch.float64
spec=ex.extrapolated_candidate(problem,s['joint_state'],d,dc,2.,folder/'trial_2',s['controller']['next_trust_radius'])
r=spec['record']
print('cheap',r['reasons'],r['C2'],r['sigma0'],r['initial']['original_loss'],r['initial']['NC'],r['initial']['charm'],r['actual_parameter_norm'],r['correction_from_historical_norm'],flush=True)
assert not r['reasons'] and not cont.cheap_reasons(r['initial'])
problem.model.load_state_dict(spec['state'])
audit=cont.initial_audit(problem)
assert not cont.cheap_reasons(audit)
bk.bk_config=replace(bk.bk_config,C2=float(problem.model.c2()))
layer=run.SixRapidityLoss(bk,problem)
layer.calibration=copy.deepcopy(s['calibration'])
with torch.no_grad():
    baseline=layer.terms(s['spectra'])[0].item()
    assert abs(baseline-s['metrics']['total_loss'])<1e-12
    ft=time.perf_counter()
    n=problem.model(problem.r)
    out=layer(n)
    old.sync()
    duration=time.perf_counter()-ft
    m=run.save_point(folder/'trial_2',problem,out,n,audit,layer)
    reasons=run.rejection(s['metrics'],m,audit)
    assert torch.isfinite(out.spectra).all() and layer.forward_calls==1
    assert bk._api.last_coupling_binding['evaluated_c2']==r['C2']==bk._api.last_coupling_binding['adaptation_c2']
    old.write(folder/'result.json',dict(status='experimental_single_probe_only',accepted_checkpoint=False,
               baseline_checkpoint=str(src/'final.pt'),source_hash=old.sha(src/'final.pt'),base_iteration=78,
               proposal='2 * (iteration78 - iteration73) / 5, QP correction, sigma profile',C2=r['C2'],sigma0=r['sigma0'],
               seed=7,MC=100000,backwards=0,forwards=1,high_budget_check=False,seconds=duration,
               original_audit=audit,before=s['metrics'],after=m,reasons=reasons,main_budget_pass=not reasons))
    print('result',baseline,m['total_loss'],reasons,duration,flush=True)
