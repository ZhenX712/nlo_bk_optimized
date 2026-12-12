"""EXPERIMENTAL high-budget restoration with full-grid constraint projection.

Existing CUDA VJPs, RK2 adjoints, Filon and production kernels are unchanged.
Only active initial constraints need VJPs; BK backwards are objective VJPs.
"""
import argparse
from dataclasses import replace
import importlib.util,json,math,time,traceback
from pathlib import Path
import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.optimize import minimize
import torch
from direct_initial_state_optimization import (
    FullGridLogits,SpectralObjective,load_input,atomic_json,save_flow,physical_audit,
    formal_module,digest)
from nlo_torch.bk.differentiable import solve_bk_differentiable

ROOT=Path(__file__).resolve().parents[1]
PREVIOUS=ROOT/'results/experimental_gradient_optimization'
DEFAULT=ROOT/'results/constrained_gradient_optimization'

def policy():
    spec=importlib.util.spec_from_file_location('pinned_restoration_policy',PREVIOUS/'formal_sources/spectral_policy.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
POLICY=policy()

def setup(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    torch.set_default_dtype(torch.float64);torch.set_num_threads(4)
    if not (output/'physical_input.pt').exists():load_input(PREVIOUS,output)
    data=torch.load(output/'physical_input.pt',weights_only=False)
    provenance=json.loads((output/'input_provenance.json').read_text())
    r,n,k=(data[key].cuda() for key in ('r','N0','k'))
    # Read-only reuse of the exact previous Filon geometry and formal taper.
    objective=SpectralObjective(r,k,provenance['formal_config'],PREVIOUS)
    source=provenance['source_config']['bk_settings'];from nlo_torch.bk.config import BKConfig
    from dataclasses import fields
    base=BKConfig();kw={}
    for field in fields(base):
        v=source[field.name];old=getattr(base,field.name)
        if hasattr(old,'name'):v=type(old)[v.rsplit('.',1)[-1]]
        if isinstance(old,tuple):v=tuple(v)
        kw[field.name]=v
    bk=BKConfig(**kw);config=provenance['formal_config']
    assert bk.C2==0.77971565338098747 and len(r)==571 and len(k)==8002
    model=FullGridLogits(n)
    assert int(model.active.sum())==566 and torch.equal(model(),n)
    return r,n,k,bk,config,objective,model

def negative_residuals(s,objective):
    return (objective.config['constraints']['positive_floor']-s)/objective.scale

def restoration_loss(s,objective):
    residual=negative_residuals(s,objective)
    return POLICY.focused_penalty({str(i):row for i,row in enumerate(residual)},topk=32,margin=0.)

def strict_slope_residuals(s,objective):
    return s.diff(dim=-1)/(objective.k.log().diff()*objective.slope_scale)+objective.config['constraints']['monotonicity_margin']

def worst_interval(s,y,k,floor):
    flat=int(s.argmin());iy,ik=divmod(flat,s.shape[-1]);left=right=ik
    while left>0 and float(s[iy,left-1])<floor:left-=1
    while right+1<len(k) and float(s[iy,right+1])<floor:right+=1
    return dict(y=float(y[iy]),iy=iy,left=left,right=right,k_low=float(k[left]),k_high=float(k[right]),minimum=float(s[iy,ik]),k_at_minimum=float(k[ik]))

def violation_metrics(s,y,objective):
    r=negative_residuals(s,objective).relu();slopes=strict_slope_residuals(s,objective);rows=[]
    for i,yy in enumerate(y.tolist()):
        top=r[i].topk(min(32,r.shape[-1])).values
        rows.append(dict(y=yy,minimum=float(s[i].min()),k_at_minimum=float(objective.k[s[i].argmin()]),
             negative_points=int((s[i]<0).sum()),below_floor=int((r[i]>0).sum()),maximum=float(r[i].max()),
             topk_mean=float(top.mean()),topk_square_mean=float(top.square().mean()),
             integral_logk=float(torch.trapezoid(r[i],objective.k.log())),
             rising_intervals=int((s[i].diff()>0).sum()),strict_decrease_violations=int((slopes[i]>0).sum())))
    worst=worst_interval(s,y,objective.k,objective.config['constraints']['positive_floor'])
    return dict(focused=float(restoration_loss(s,objective)),maximum=float(r.max()),
                topk_square_sum=sum(x['topk_square_mean'] for x in rows),integral_logk=sum(x['integral_logk'] for x in rows),
                negative_points=sum(x['negative_points'] for x in rows),below_floor=sum(x['below_floor'] for x in rows),worst=worst,by_y=rows)

def forward(r,n,bk,samples,seed,objective,replay=None,gradient=False):
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    with torch.set_grad_enabled(gradient):
        f=solve_bk_differentiable(r,n,replace(bk,MCINTPOINTS=samples),2.,seed,method='adaptive',replay=replay)
        s=objective.spectra(f.N)
    torch.cuda.synchronize()
    return f,s,dict(forward_s=time.perf_counter()-start,forward_peak_bytes=torch.cuda.max_memory_allocated())

def baseline_folder(samples):
    return PREVIOUS/('update_00/before' if samples==2048 else f'cross_mc{samples}_seed7_initial')

def analyze_budget(output,samples):
    r,n0,k,bk,config,obj,model=setup(output);folder=Path(output)/f'analysis_mc{samples}';folder.mkdir(exist_ok=True)
    plan=torch.load(baseline_folder(samples)/'replay.pt',weights_only=False).to('cuda')
    n=model();f,s,timing=forward(r,n,bk,samples,7,obj,replay=plan,gradient=True)
    baseline=torch.load(baseline_folder(samples)/'state.pt',weights_only=False)
    assert torch.equal(f.N.detach().cpu(),baseline['NrY']), 'Archived original-initial replay mismatch'
    metrics=violation_metrics(s.detach(),f.y,obj)
    region_path=Path(output)/'reference_worst_interval.json'
    if samples==100000:atomic_json(region_path,metrics['worst'])
    region=json.loads(region_path.read_text()) if region_path.exists() else metrics['worst']
    residual=negative_residuals(s,obj)
    direct_s=obj.spectra(n[None,:])
    mono=strict_slope_residuals(direct_s,obj)[0]
    iy=int((f.y-region['y']).abs().argmin());left,right=region['left'],region['right']
    components={
      'positive_all_y':restoration_loss(s,obj),
      'positive_y2':POLICY.focused_penalty({'Y2':residual[-1]},32),
      'positive_worst_interval':POLICY.focused_penalty({'region':residual[iy,left:right+1]},32),
      'initial_strict_decrease_violation':POLICY.focused_penalty({'Y0':mono},32),
      'initial_nearest_strict_constraint':mono.max(),
      'evolved_strict_decrease':POLICY.focused_penalty({str(i):v for i,v in enumerate(strict_slope_residuals(s[1:],obj))},32)}
    gradients={};record=dict(experimental=True,samples=samples,seed=7,metrics=metrics,components={},timing=timing,
        replay_trajectory_bitwise_equal=True,reference_interval=region,training_allowed_for_positivity=metrics['maximum']>0,
        scope='Real FP64 forward and component VJPs on archived exact original-initial sampling/accepted stages')
    for name,loss in components.items():
        start=time.perf_counter()
        zero=bool(loss.detach()==0) and name!='initial_nearest_strict_constraint'
        if zero:gn,gz=torch.zeros_like(n),torch.zeros_like(model.logits)
        else:gn,gz=torch.autograd.grad(loss,(n,model.logits),retain_graph=True)
        torch.cuda.synchronize()
        assert gn.dtype==gz.dtype==torch.float64 and bool(torch.isfinite(gn).all()&torch.isfinite(gz).all())
        gradients[name]=dict(N0=gn.detach().cpu(),logits=gz.detach().cpu())
        record['components'][name]=dict(value=float(loss.detach()),N0_norm=float(gn.norm()),logits_norm=float(gz[model.active].norm()),backward_s=time.perf_counter()-start,
            exact_zero_gradient=zero,peak_bytes=torch.cuda.max_memory_allocated())
        torch.save(dict(r=r.cpu(),N0=n0.cpu(),k=k.cpu(),y=f.y.cpu(),NrY=f.N.detach().cpu(),spectrum=s.detach().cpu(),active=model.active.cpu(),gradients=gradients),folder/'gradients.pt')
        atomic_json(folder/'analysis.json',record)
        print('component',samples,name,record['components'][name],flush=True)
    atomic_json(folder/'analysis.json',record)
    return record

class InitialConstraints:
    """Original inequalities on a full-grid log-N quintic, with no NN certificate.

    Gamma is 0.5*d(log N)/d(log r). Cap/nonnegative tolerances and the small-r
    probe are the original formal ones. The original neural gamma-nonincreasing
    certificate is separately audited, not silently assumed for free samples.
    """
    def __init__(self,r,n0,objective):
        self.r,self.reference,self.obj=r,n0,objective;self.config=objective.config
        x=np.log(r.cpu().numpy());identity=np.eye(len(x),dtype=np.float64)
        spline=make_interp_spline(x,identity,k=5,axis=0)
        points=np.linspace(np.log(1e-5),np.log(1e3),12001)
        second_spline=spline.derivative(2);count=len(second_spline.t)-second_spline.k-1
        self.gamma_certificate=r.new_tensor(.5*second_spline.c[:count])
        greville=np.array([second_spline.t[i+1:i+1+second_spline.k].mean() for i in range(count)])
        self.cert_pivot=torch.as_tensor(np.clip(np.searchsorted(x,greville,side='right')-1,0,len(x)-2),device=r.device)
        self.gamma_map=r.new_tensor(.5*spline(points,1));self.gamma_slope_map=r.new_tensor(.5*spline(points,2))
        self.small_map=r.new_tensor(.5*spline(math.log(self.config['physics']['small_r_max']),1))
        pivot=np.clip(np.searchsorted(x,points,side='right')-1,0,len(x)-2)
        self.pivot=torch.as_tensor(pivot,device=r.device);self.x=r.new_tensor(x)
        self.dx=r.new_tensor(np.diff(x));self.gamma_x=r.new_tensor(points)
        self.small_pivot=int(np.clip(np.searchsorted(x,math.log(self.config['physics']['small_r_max']))-1,0,len(x)-2))
        self.geometry_version='centered_identity_quintic_v1'
        ell=n0.log();ulp=(torch.nextafter(ell,torch.full_like(ell,float('inf')))-ell).abs()
        self.gamma_roundoff_inward=64*(self.gamma_certificate.abs()@ulp)
        self.fixed=(n0==0)|(n0==1);self.fixed[0]=True
        self.boundary_indices=[int(torch.argmin(abs(objective.k-v))) for v in (.1,1.,10.,20.)]
    def gamma_fields(self,n,need_prime=True):
        logs=n.log();local=logs[self.pivot]
        centred=logs[None,:]-local[:,None]
        gamma=(self.gamma_map*centred).sum(-1)
        affine_slope=(logs[self.pivot+1]-local)/self.dx[self.pivot]
        affine=self.x[None,:]-self.x[self.pivot,None]
        gamma_prime=(self.gamma_slope_map*(centred-affine_slope[:,None]*affine)).sum(-1) if need_prime else None
        small=self.small_map@(logs-logs[self.small_pivot])
        return gamma,gamma_prime,small

    def families(self,n,qp=False):
        s=self.obj.spectra(n[None,:])[0];gamma,gamma_prime,small=self.gamma_fields(n,need_prime=not qp)
        if qp:
            # Derivative B-spline basis is nonnegative and sums to one. Bounding
            # all its coefficients is a conservative sufficient certificate;
            # the original 12001 pointwise inequalities remain the final audit.
            ell=n.log();local=ell[self.cert_pivot]
            slope=(ell[self.cert_pivot+1]-local)/self.dx[self.cert_pivot]
            centred=ell[None,:]-local[:,None]-slope[:,None]*(self.x[None,:]-self.x[self.cert_pivot,None])
            gamma_prime=(self.gamma_certificate*centred).sum(-1)+self.gamma_roundoff_inward
        values=dict(Y0_positive=(self.config['constraints']['positive_floor']-s)/self.obj.scale,
          Y0_strict_decrease=strict_slope_residuals(s[None,:],self.obj)[0],
          initial_N_nondecreasing=n[:-1]-n[1:],gamma_lower=-gamma-1e-12,
          gamma_cap=gamma-self.config['physics']['gamma_max']-1e-12,
          gamma_nonincreasing=gamma_prime-1e-12,
          small_r_gamma=(self.config['physics']['small_r_gamma_min']-small).reshape(1))
        return values
    def audit(self,n,spectrum=None):
        with torch.no_grad():
            values=self.families(n);gamma,slope,small=self.gamma_fields(n)
            groups={name:dict(maximum=float(v.max()),violations=int((v>0).sum()),focused=float(POLICY.focused_penalty({name:v},32))) for name,v in values.items()}
            return dict(passed=all(v['violations']==0 for v in groups.values()) and torch.equal(n[self.fixed],self.reference[self.fixed])
                and bool(((n>=0)&(n<=1)).all()),families=groups,
                fixed_boundary_equal=torch.equal(n[self.fixed],self.reference[self.fixed]),N_range=[float(n.min()),float(n.max())],
                gamma_min=float(gamma.min()),gamma_max=float(gamma.max()),small_r_gamma=float(small),
                gamma_nonincreasing_original_structural_audit=dict(maximum_dgamma_dlogr=float(slope.max()),violations=int((slope>1e-12).sum()),
                  enforcement='Included as a restoration inequality at the unchanged original 1e-12 threshold; finite-grid evaluation of the same derivative definition'),
                adjacent_k_intervals=len(self.obj.k)-1,all_band_junctions_checked=True,geometry_version=self.geometry_version)
    def guards(self,n,baseline,baseline_n=None):
        now=self.audit(n);fail=[]
        with torch.no_grad():
            previous_values=self.families(self.reference if baseline_n is None else baseline_n)
            candidate_values=self.families(n)
        for name,b in baseline['families'].items():
            c=now['families'][name]
            broken=(previous_values[name]<=0)&(candidate_values[name]>0)
            if bool(broken.any()):fail.append(dict(family=name,reason='previously satisfied individual inequalities broken',count=int(broken.sum()),maximum_new_residual=float(candidate_values[name][broken].max())))
            if b['violations']==0 and c['violations']>0:fail.append(dict(family=name,reason='previously satisfied constraint broken',before=b,after=c))
            elif b['violations']>0 and (c['maximum']>b['maximum'] or c['focused']>=b['focused']):fail.append(dict(family=name,reason='infeasible family not restored',before=b,after=c))
        if not now['fixed_boundary_equal'] or now['N_range'][0]<0 or now['N_range'][1]>1:fail.append(dict(family='physical_boundaries',reason='fixed node or unit interval changed'))
        return not fail,now,fail

def amplitude_from_active(model,z):
    full=torch.zeros_like(model.logits).index_copy(0,model.active.nonzero().flatten(),z)
    return torch.func.functional_call(model,{'logits':full})

def project_qp(d,A,b,radius):
    """Full-dimensional projection; sparse QP + exact trust-ball multiplier.

    Solvers only propose points. The unrelaxed nonlinear formal constraints are
    always checked before accepting a candidate or invoking BK.
    """
    import osqp
    from scipy import sparse
    d=np.asarray(d,dtype=np.float64);A=np.asarray(A,dtype=np.float64).reshape(-1,len(d));b=np.asarray(b,dtype=np.float64)
    lengths=np.linalg.norm(A,axis=1);zero=lengths==0
    if np.any(zero&(b<0)):raise RuntimeError('Infeasible zero-Jacobian constraint')
    A,b,lengths=A[~zero],b[~zero],lengths[~zero]
    necessary=np.maximum(-b,0)/lengths
    if necessary.max(initial=0)>radius*(1+1e-12):raise RuntimeError('Infeasible trust region: required radius >= '+str(float(necessary.max())))
    AA=A/lengths[:,None];upper=b/(lengths*radius)
    matrix=sparse.vstack((sparse.csc_matrix(AA),sparse.eye(len(d),format='csc')),format='csc')
    lower=np.r_[np.full(len(A),-np.inf),np.full(len(d),-1.)]
    bounds=np.r_[upper,np.ones(len(d))]
    q=-d/radius;calls=[]
    def solve(multiplier):
        solver=osqp.OSQP();solver.setup(P=sparse.eye(len(d),format='csc')*(1+multiplier),q=q,A=matrix,l=lower,u=bounds,
            eps_abs=1e-9,eps_rel=1e-9,eps_prim_inf=1e-14,eps_dual_inf=1e-14,max_iter=30000,polishing=True,verbose=False,scaled_termination=True)
        sol=solver.solve(raise_error=False)
        calls.append(dict(multiplier=multiplier,status=sol.info.status,iterations=int(sol.info.iter),primal_residual=float(sol.info.prim_res),dual_residual=float(sol.info.dual_res)))
        if sol.x is None or sol.info.status_val in (3,4,5,6):raise RuntimeError('QP infeasible: '+sol.info.status)
        if not np.isfinite(sol.x).all():raise RuntimeError('Nonfinite QP solution')
        return sol.x
    u=solve(0.)
    if np.linalg.norm(u)>1+1e-10:
        lo,hi=0.,1.
        for _ in range(45):
            trial=solve(hi)
            if np.linalg.norm(trial)<=1:break
            lo,hi=hi,2*hi
        else:raise RuntimeError('Infeasible L2 trust ball: minimum-norm feasible point exceeds radius')
        for _ in range(35):
            mid=(lo+hi)/2;trial=solve(mid)
            if np.linalg.norm(trial)>1:lo=mid
            else:hi=mid;u=trial
    p=radius*u;raw_error=np.maximum(A@p-b,0)
    normalized=float((raw_error/lengths).max(initial=0))
    info=dict(success=calls[-1]['status'].startswith('solved'),solver='OSQP',calls=calls,
              linear_max_violation=float(raw_error.max(initial=0)),normalized_violation=normalized,
              trust_norm=float(np.linalg.norm(p)),dimension=len(d),active_rows=len(A))
    if normalized>1e-9 or np.linalg.norm(p)>radius*(1+1e-9):raise RuntimeError('QP unresolved: '+json.dumps(info))
    return p,info


def projected_direction(model,constraints,gradient,radius,output,proposal_norm=None):
    z=model.logits[model.active].detach();g=gradient[model.active].detach();raw=-min(radius,proposal_norm if proposal_norm is not None else radius)*g/g.norm()
    def families(v):return constraints.families(amplitude_from_active(model,v),qp=True)
    baseline=families(z);names=list(baseline);sizes=[baseline[n].numel() for n in names]
    offsets=np.cumsum([0]+sizes);values=torch.cat([baseline[n].flatten() for n in names]).detach()
    # Already feasible inequalities remain hard. Existing violations must improve
    # with reflection into the feasible interior. Half the existing feasible
    # slack is retained. These stricter local targets do not change formal thresholds.
    target=torch.where(values<=0,-.5*values,-2.*values)
    selected=set();rows={};rounds=[]
    def vec(v):return torch.cat([w.flatten() for w in families(v).values()])
    p=raw.clone();nonlinear_certificate=False
    original_n=amplitude_from_active(model,z).detach();original_audit=constraints.audit(original_n)
    for iteration in range(100):
        _,change=torch.autograd.functional.jvp(vec,z,p,create_graph=False)
        predicted=change-target
        if iteration>0:
            candidate=amplitude_from_active(model,z+p).detach()
            safe,_,_=constraints.guards(candidate,original_audit,baseline_n=original_n)
            if safe:
                nonlinear_certificate=True
                rounds.append(dict(round=iteration,working_rows=len(selected),unrelaxed_nonlinear_initial_guards_pass=True));break
        add=[]
        pred_cpu=predicted.detach().cpu().numpy()
        for name,start,stop in zip(names,offsets[:-1],offsets[1:]):
            part=pred_cpu[start:stop]
            if part.max(initial=-np.inf)<=0:continue
            if name.startswith('gamma_') and len(part)==len(constraints.gamma_x):
                # One separating worst point per native spline interval avoids
                # repeatedly selecting adjacent samples of a single peak.
                bins=torch.searchsorted(constraints.x,constraints.gamma_x,right=True).clamp(1,len(constraints.x)-1).cpu().numpy()
                edges=np.r_[0,1+np.flatnonzero(np.diff(bins)),len(part)]
                for a,b in zip(edges[:-1],edges[1:]):
                    j=a+int(np.argmax(part[a:b]))
                    if part[j]>0:add.append(start+j)
            elif name.startswith('Y0_'):
                peaks=np.r_[True,part[1:]>=part[:-1]] & np.r_[part[:-1]>=part[1:],True] & (part>0)
                add.extend((start+np.flatnonzero(peaks)).tolist())
            else:add.extend((start+np.flatnonzero(part>0)).tolist())
        if iteration==0:
            # Nearest initial spectral constraints are near-active even before a
            # predicted crossing. No BK VJP is used for these Jacobian rows.
            for j in (0,1):
                part=values[offsets[j]:offsets[j+1]]
                add.extend((offsets[j]+part.topk(8).indices).tolist())
        group_error={name:float(predicted[a:b].max()) for name,a,b in zip(names,offsets[:-1],offsets[1:])}
        if iteration==0:
            for a,b in zip(offsets[:-1],offsets[1:]):
                current=values[a:b]
                if float(current.max())>0:add.extend((a+current.topk(min(16,len(current))).indices).tolist())
        new=sorted(set(idx for idx in add if idx not in selected))
        progress=dict(round=iteration,working_rows=len(selected),linearized_group_error=group_error,rounds=rounds)
        atomic_json(Path(str(output)+'.progress.json'),progress)
        print('QP separation',iteration,len(selected),group_error,flush=True)
        if float(predicted.max())<=1e-12:
            rounds.append(dict(round=iteration,working_rows=len(selected),linearized_all_rows_max=float(predicted.max())));break
        if not new:raise RuntimeError('Working-set projection stalled with violating linearized constraints: '+str(float(predicted.max())))
        leaf=z.detach().requires_grad_();residual_vector=vec(leaf)
        for start in range(0,len(new),8):
            batch=new[start:start+8]
            seeds=residual_vector.new_zeros((len(batch),len(residual_vector)))
            seeds[torch.arange(len(batch),device=z.device),torch.tensor(batch,device=z.device)]=1.
            jac,=torch.autograd.grad(residual_vector,leaf,seeds,is_grads_batched=True,retain_graph=True)
            for idx,row in zip(batch,jac):rows[idx]=row.detach().cpu().numpy();selected.add(idx)
        ids=sorted(selected);A=np.stack([rows[idx] for idx in ids]);b=target[ids].cpu().numpy()
        try: candidate,info=project_qp(raw.cpu().numpy(),A,b,radius)
        except Exception as exc:
            atomic_json(Path(str(output)+'.conflict.json'),dict(radius=radius,error=str(exc),
                rows=[dict(index=idx,family=names[int(np.searchsorted(offsets[1:],idx,side='right'))],residual=float(values[idx]),required_change=float(target[idx]),jacobian_norm=float(np.linalg.norm(rows[idx]))) for idx in ids]))
            raise
        p=z.new_tensor(candidate)
        rounds.append(dict(round=iteration,working_rows=len(ids),QP=info,new_constraints=[dict(index=int(idx),family=names[int(np.searchsorted(offsets[1:],idx,side='right'))],residual=float(values[idx])) for idx in new]))
    else:raise RuntimeError('All-constraint linearized separation did not converge in 100 active-set rounds')
    result=dict(radius=radius,unprojected_slope=float(g@raw),projected_slope=float(g@p),
        unrelaxed_nonlinear_initial_guards_pass=nonlinear_certificate,roundoff_inward_coefficient_max=float(constraints.gamma_roundoff_inward.max()),
        cosine=float(torch.dot(raw,p)/(raw.norm()*p.norm())) if float(p.norm()) else None,
        dimension=int(model.active.sum()),working_rows=len(selected),rounds=rounds,
        gamma_QP_certificate='Nonnegative derivative B-spline coefficient bound: sufficient, conservative; final audit uses original pointwise definition',constraint_family_sizes=dict(zip(names,sizes)),initially_infeasible_families=[name for name in names if bool((baseline[name]>0).any())],local_protection='retain half of feasible slack; reflect existing positive residuals inside by their own magnitude; final official thresholds unchanged')
    torch.save(dict(raw=raw.cpu(),projected=p.cpu(),active=model.active.cpu(),logits=model.logits.detach().cpu(),gradient=gradient.cpu()),Path(str(output)+'.pt'))
    atomic_json(Path(str(output)+'.json'),result)
    return p,result

def probe_projection(output,radius,proposal_norm=None):
    r,n0,k,bk,config,obj,model=setup(output)
    constraints=InitialConstraints(r,n0,obj)
    baseline=constraints.audit(n0);atomic_json(Path(output)/'initial_constraints.json',baseline)
    data=torch.load(Path(output)/'analysis_mc100000/gradients.pt',weights_only=False)
    gradient=data['gradients']['positive_all_y']['logits'].cuda()
    folder=Path(output)/'projection_probe_roundoff_safe';folder.mkdir(exist_ok=True)
    start=time.perf_counter()
    p,info=projected_direction(model,constraints,gradient,radius,folder/f'radius_{radius:g}',proposal_norm=proposal_norm)
    old=model.logits.detach().clone();trials=[]
    for alpha in (1.,.5,.25,.125,.0625,.03125,.015625):
        with torch.no_grad():model.logits[model.active]=old[model.active]+alpha*p
        candidate=model().detach();passed,audit,failures=constraints.guards(candidate,baseline)
        item=dict(alpha=alpha,initial_guard_pass=passed,audit=audit,failures=failures,
                  predicted_decrease=float(-alpha*gradient[model.active]@p),delta_N0_Linf=float((candidate-n0).abs().max()))
        trials.append(item);atomic_json(folder/f'trials_{radius:g}.json',dict(projection=info,trials=trials,seconds=time.perf_counter()-start))
        print('probe',radius,alpha,passed,[(v['family'],v['reason']) for v in failures],flush=True)
        if passed:
            torch.save(dict(logits=model.logits.detach().cpu(),N0=candidate.cpu(),projection=info,alpha=alpha),folder/f'candidate_{radius:g}.pt');break
    return trials

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',default=str(DEFAULT));parser.add_argument('--analyze-budget',type=int,choices=[2048,100000,500000]);parser.add_argument('--probe',action='store_true');parser.add_argument('--radius',type=float,default=.001);parser.add_argument('--proposal-norm',type=float);args=parser.parse_args()
    try:
        if args.analyze_budget:analyze_budget(Path(args.output),args.analyze_budget)
        elif args.probe:probe_projection(Path(args.output),args.radius,args.proposal_norm)
    except Exception:
        path=Path(args.output);path.mkdir(parents=True,exist_ok=True)
        (path/f'failure_analysis_{args.analyze_budget}.txt').write_text(traceback.format_exc());raise
