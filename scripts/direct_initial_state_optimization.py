"""EXPERIMENTAL full-grid initial-state descent using actual FP64 NLO BK.

No emulator, neural network, HERA loss or trainable C2. Every candidate must
lower both the recorded-stage replay loss and a fresh adaptive/importance loss.
The production acceptance_gate is neither imported nor changed.
"""
import argparse
from dataclasses import fields,replace
import hashlib,importlib.util,json,math,time,traceback
from pathlib import Path
import numpy as np
from scipy.special import betaincc
import torch
from nlo_torch.bk.config import BKConfig
from nlo_torch.bk.differentiable import solve_bk_differentiable
from nlo_torch.numerics.momentum_differentiable import make_filon_plan,fourier_bessel_differentiable

FORMAL=Path('/home/a/xie/nlobk_formal/3phase_gamma_flexible')
DEFAULT_INPUT=FORMAL/'results/archive/smooth_y0_old_emulator_seed_22'
DEFAULT_OUTPUT=Path('results/experimental_gradient_optimization')

def atomic_json(path,data):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def formal_module(name):
    path=FORMAL/'src'/f'{name}.py'
    if not path.exists():path=Path(__file__).resolve().parents[1]/'results/experimental_gradient_optimization/formal_sources'/f'{name}.py'
    spec=importlib.util.spec_from_file_location('formal_'+name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def load_input(folder,output):
    folder=Path(folder);evolution=folder/'bk_evolution_k1fin_corrected'
    bundle=(folder/'physical_initial.csv').exists()
    if bundle:
        archived=json.loads((folder/'input_provenance.json').read_text())
        settings=archived['source_config'];config=archived['formal_config']
        values=np.loadtxt(folder/'physical_initial.csv',delimiter=',',skiprows=1)
        r,n=values[:,0].copy(),values[:,1].copy()
        k=np.loadtxt(folder/'formal_momentum_grid.csv',delimiter=',',skiprows=1)
        c2=archived['C2']
        for name,key in (('physical_initial.csv','physical_csv_sha256'),('formal_momentum_grid.csv','momentum_csv_sha256')):
            if key in archived and digest(folder/name)!=archived[key]:raise ValueError('Physical source bundle hash mismatch')
    else:
        settings=json.loads((evolution/'run_config.json').read_text())
        config=json.loads((folder/'config.json').read_text())
        with np.load(evolution/'evolution.npz',allow_pickle=False) as data:
            r=data['r'].copy();n=data['N'][0].copy();c2=float(data['C2'])
        with np.load(folder/'phase3/predictions.npz',allow_pickle=False) as data:
            k=data['k'].copy()
            np.testing.assert_array_equal(r,data['BK_r'])
            np.testing.assert_allclose(n,np.exp(data['BK_log_N'][0]),rtol=1e-12,atol=2e-15)
            assert float(data['C2'])==c2==settings['C2']
    assert len(r)==571 and n.dtype==np.float64 and np.all((n>=0)&(n<=1))
    assert np.all(k>0) and np.all(np.diff(k)>0)
    base=BKConfig();kw={}
    for field in fields(base):
        val=settings['bk_settings'][field.name];old=getattr(base,field.name)
        if hasattr(old,'name'):val=type(old)[val.rsplit('.',1)[-1]]
        if isinstance(old,tuple):val=tuple(val)
        kw[field.name]=val
    bk=BKConfig(**kw)
    report=dict(by_Y=archived['documented_failed_slices']) if bundle else json.loads((evolution/'result.json').read_text())
    rows=report.get('by_Y',[])
    if isinstance(rows,dict):rows=list(rows.values())
    assert any(x.get('S_min',0)<0 for x in rows),'Source must have documented true-BK spectral failure'
    source_files=archived['files_sha256'] if bundle else {str(p):digest(p) for p in (evolution/'evolution.npz',evolution/'run_config.json',evolution/'result.json',folder/'config.json',folder/'phase3/predictions.npz')}
    meta=dict(experimental=True,source=archived['source'] if bundle else str(folder),C2=c2,source_config=settings,formal_config=config,
              documented_failed_slices=[x for x in rows if x.get('S_min',0)<0],
              files_sha256=source_files,
              source_selection='Confirmed negative Y=2 real-BK spectrum within user-selected 3phase_gamma_flexible. Newer spectra were not substituted because several already pass positivity.',
              full_initial_degrees=571,independent_interior_logits=int(((n>0)&(n<1)).sum())-int(0<n[0]<1),exact_zero_nodes=int((n==0).sum()),exact_one_nodes=int((n==1).sum()),fixed_lower_boundary=True)
    atomic_json(output/'input_provenance.json',meta)
    torch.save(dict(r=torch.from_numpy(r),N0=torch.from_numpy(n),k=torch.from_numpy(k),C2=c2),output/'physical_input.pt')
    np.savetxt(output/'physical_initial.csv',np.column_stack((r,n)),delimiter=',',header='r,N0',comments='',fmt='%.17e')
    np.savetxt(output/'formal_momentum_grid.csv',k,delimiter=',',header='k',comments='',fmt='%.17e')
    meta.update(physical_csv_sha256=digest(output/'physical_initial.csv'),momentum_csv_sha256=digest(output/'formal_momentum_grid.csv'))
    atomic_json(output/'input_provenance.json',meta)
    return torch.from_numpy(r).cuda(),torch.from_numpy(n).cuda(),torch.from_numpy(k).cuda(),bk,config

class FullGridLogits(torch.nn.Module):
    """571 logits, with exact saturated endpoints and a bit-exact origin.

    N(delta)=N_ref + sigmoid(logit_ref+delta)-sigmoid(logit_ref).
    At delta=0 the original FP64 input is reproduced bit-for-bit. Exact 0/1 and
    the fixed lower-r boundary are held exactly, rather than epsilon-clipped.
    """
    def __init__(self,n):
        super().__init__();self.register_buffer('reference',n.clone())
        active=(n>0)&(n<1);active[0]=False
        self.register_buffer('active',active)
        safe=torch.where(active,n,n.new_tensor(.5))
        self.register_buffer('base_logit',safe.log()-torch.log1p(-safe))
        self.register_buffer('base_sigmoid',self.base_logit.sigmoid())
        self.logits=torch.nn.Parameter(torch.zeros_like(n))
    def forward(self):
        change=(self.base_logit+self.logits).sigmoid()-self.base_sigmoid
        return torch.where(self.active,self.reference+change,self.reference)

class SpectralObjective:
    def __init__(self,r,k,config,output):
        self.r,self.k,self.config=r,k,config
        path=output/'filon_plan.pt'
        if path.exists():self.plan=torch.load(path,weights_only=False).to(r.device)
        else:
            start=time.perf_counter();print('Building original FP64 Filon plan on full formal k grid',len(k),flush=True)
            self.plan=make_filon_plan(r[:-1].cpu(),k.cpu(),rmax=850.,panels=8192,moment_order=24,spline_degree=5)
            # Apply the archived physical taper at Filon interpolation nodes.
            rr=r[:-1].cpu().numpy();edges=np.unique(np.r_[0,np.geomspace(rr[0]*1e-3,850.,8193),rr[(rr>0)&(rr<850.)],850.])
            centre=(edges[:-1]+edges[1:])/2;half=np.diff(edges)/2
            lobatto=np.array([-1.,-np.sqrt(3/7),0.,np.sqrt(3/7),1.])
            nodes=(centre[:,None]+half[:,None]*lobatto).reshape(-1)
            taper=config['fourier']['taper']
            self.plan.moments*=torch.from_numpy(betaincc(6,6,np.clip((nodes-taper[0])/(taper[1]-taper[0]),0,1)))
            torch.save(self.plan,path)
            atomic_json(output/'filon_plan_metadata.json',dict(experimental=True,seconds=time.perf_counter()-start,
              k_points=len(k),k_sha256=hashlib.sha256(k.cpu().numpy().tobytes()).hexdigest(),normalization='2*pi',
              excluded_final_BK_boundary_node=True,taper=taper,panels=8192,moment_order=24,spline_degree=5))
            self.plan=self.plan.to(r.device)
        self.scale=(.01/(1+(k/2).square()).square()).clamp_min(1e-9)
        self.slope_scale=((self.scale[:-1]+self.scale[1:])*.5).clamp_min(1e-8)
        self.bands=[(.01,.1),(.1,1.),(1.,10.),(10.,20.),(20.,100.0000001)]
    def spectra(self,n):return fourier_bessel_differentiable(self.r[:-1],n[...,:-1],self.k,plan=self.plan)
    def loss(self,s):
        # The same formal positive floor and momentum normalization, now at EVERY
        # output rapidity. Equal band means prevent small high-k values vanishing.
        floor=self.config['constraints']['positive_floor']
        positive=((floor-s)/self.scale).relu().square()
        slope=s.diff(dim=-1)/(self.k.log().diff()*self.slope_scale)
        margin=self.config['constraints'].get('monotonicity_margin',0.)
        decreasing=(slope+margin).relu().square()
        parts=[];rows=[]
        for lo,hi in self.bands:
            use=(self.k>=lo)&(self.k<hi)
            edge=use[:-1]&use[1:]
            a=positive[:,use].mean(-1);b=decreasing[:,edge].mean(-1)
            parts.append(a+b)
            rows.append(dict(k_min=lo,k_max=min(hi,100.),negative_count=(s[:,use]<0).sum(-1).tolist(),
                             negative_loss=a.detach().cpu().tolist(),shape_loss=b.detach().cpu().tolist(),
                             minimum=s[:,use].detach().min(-1).values.cpu().tolist()))
        return torch.stack(parts).mean(),rows

@torch.no_grad()
def physical_audit(r,n,k,s,ys,config):
    policy=formal_module('spectral_policy')
    # Call the original strict monotonicity checker on its original Y0/Y2 scope.
    ids=[int((ys-y).abs().argmin()) for y in (0,2)]
    mono=policy.monotonicity_report(s[ids],k,config['constraints'],enforced=True)
    bands=[]
    scale=(.01/(1+(k/2).square()).square()).clamp_min(1e-9)
    normalized_slope=s.diff(dim=-1)/(k.log().diff()*((scale[:-1]+scale[1:])*.5).clamp_min(1e-8))
    for j,y in enumerate(ys.tolist()):
        ds=s[j].diff();bands.append(dict(y=y,minimum=float(s[j].min()),nonpositive=int((s[j]<=0).sum()),
            below_formal_floor=int((s[j]<config['constraints']['positive_floor']).sum()),rising_intervals=int((ds>0).sum()),
            exact_flat_intervals=int((ds==0).sum()),strict_decrease_violations=int((normalized_slope[j]+config['constraints'].get('monotonicity_margin',0.)>0).sum())))
    v=n[0];active=(v[:-1]>0)&(v[1:]>0)
    gamma=(v[1:][active].log()-v[:-1][active].log())/(2*r.log().diff()[active])
    target=int((v>=.5).nonzero()[0])
    if target:
        fraction=(.5-v[target-1])/(v[target]-v[target-1]);radius=float((r[target-1].log()+fraction*(r[target].log()-r[target-1].log())).exp())
    else:radius=float(r[0])
    return dict(original_formal_monotonicity=mono,all_output_slices=bands,initial_gamma_min=float(gamma.min()),
        initial_gamma_max=float(gamma.max()),initial_monotonicity_violations=int((v.diff()<0).sum()),saturation_radius_N_half=radius,
        N0_exact_zero=int((v==0).sum()),N0_exact_one=int((v==1).sum()),
        formal_positivity_pass=all(x['below_formal_floor']==0 for x in bands),
        scope='Original formal positive floor/strict slope checker, plus per-slice full-grid positivity/rebound/flat diagnostics. No HERA conditions evaluated.')

def evaluate(r,n,cfg,seed,objective,replay=None,gradient=False):
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    with torch.set_grad_enabled(gradient):
        f=solve_bk_differentiable(r,n,cfg,2.,seed,method='adaptive',replay=replay)
        spectra=objective.spectra(f.N);loss,bands=objective.loss(spectra)
    torch.cuda.synchronize()
    return f,spectra,loss,dict(seconds=time.perf_counter()-start,peak_bytes=torch.cuda.max_memory_allocated(),
             loss=float(loss.detach()),bands=bands,steps=len(f.replay.steps),rejected=f.replay.rejected)

def save_flow(path,n,flow,spectra,record,**extra):
    path=Path(path);path.mkdir(parents=True,exist_ok=True)
    torch.save(dict(N0=n.detach().cpu(),r=flow.r.cpu(),y=flow.y.cpu(),NrY=flow.N.detach().cpu(),spectrum=spectra.detach().cpu(),**extra),path/'state.pt')
    torch.save(flow.replay.to('cpu'),path/'replay.pt')
    atomic_json(path/'record.json',dict(experimental=True,**record,replay=flow.replay.metadata()))

def optimize(args):
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    torch.set_default_dtype(torch.float64);torch.set_num_threads(4)
    r,n0,k,bk,config=load_input(Path(args.input),output)
    objective=SpectralObjective(r,k,config,output)
    model=FullGridLogits(n0)
    assert torch.equal(model(),n0),'Logit initialization changed actual physical initial state'
    low=replace(bk,MCINTPOINTS=2048)
    history=[];summary=dict(experimental=True,status='running',updates=history,source=str(args.input),C2=bk.C2,seed=args.seed,low_samples=2048,
                           loss='Equal means across all output rapidities and five k bands of formal-normalized positivity and strict-decrease violations',
                           high_budget=[],failures=[])
    if getattr(args,'continue_line_search',False):
        previous=json.loads((output/'summary.json').read_text())
        if previous.get('accepted_updates')!=0 or previous.get('optimization_status')!='insufficient_effective_updates':
            raise ValueError('Line-search continuation requires a completed run with zero effective updates')
        summary=previous;summary['status']='running';history=summary['updates']
        summary['failures'].append('Previous larger-step line search failed; continuing smaller scales without removing any trial')
    atomic_json(output/'summary.json',summary)
    for iteration in range(len(history),len(history)+args.updates):
        n=model();n.retain_grad()
        f,s,loss,record=evaluate(r,n,low,args.seed,objective,gradient=True)
        begin=time.perf_counter();gn,gz=torch.autograd.grad(loss,(n,model.logits));torch.cuda.synchronize()
        record.update(backward_s=time.perf_counter()-begin,forward_peak_bytes=record['peak_bytes'],peak_bytes=torch.cuda.max_memory_allocated(),gradient_N_norm=float(gn.norm()),gradient_logits_norm=float(gz.norm()),finite_gradients=bool(torch.isfinite(gn).all()&torch.isfinite(gz).all()))
        save_flow(output/f'update_{iteration:02d}/before',n,f,s,record,gradient_N0=gn.cpu(),gradient_logits=gz.cpu(),logits=model.logits.detach().cpu())
        entry=dict(iteration=iteration,before=record['loss'],gradient_N_norm=float(gn.norm()),gradient_logits_norm=float(gz.norm()),trials=[])
        history.append(entry);atomic_json(output/'summary.json',summary)
        if record['loss']==0:
            entry['status']='zero_initial_loss_no_descent_validation';summary['failures'].append('Initial loss is zero; descent cannot be claimed');break
        if not bool(torch.isfinite(gn).all()&torch.isfinite(gz).all()) or float(gz.norm())==0:
            entry['status']='nonfinite_or_zero_gradient';break
        direction=-gz/gz.norm();old=model.logits.detach().clone();predicted_slope=float(gz@direction)
        accepted=False
        for alpha in args.steps:
            with torch.no_grad():model.logits.copy_(old+alpha*direction)
            candidate=model().detach();delta=candidate-n.detach()
            trial=dict(alpha=alpha,predicted_decrease=-alpha*predicted_slope,predicted_N_decrease=float(-(gn*delta).sum()),
                       delta_N_l2=float(delta.norm()),delta_N_linf=float(delta.abs().max()),delta_logits_l2=alpha,
                       fixed_boundary_max_change=float(delta[~model.active].abs().max()),N_range=[float(candidate.min()),float(candidate.max())])
            try:
                if not bool(((candidate>=0)&(candidate<=1)).all()): raise ValueError('Actual candidate crossed physical boundaries')
                rf,rs,rl,rr=evaluate(r,candidate,low,args.seed,objective,replay=f.replay)
                trial.update(replay_loss=rr['loss'],actual_replay_decrease=record['loss']-rr['loss'],replay_s=rr['seconds'])
                save_flow(output/f'update_{iteration:02d}/trial_{alpha:g}_replay',candidate,rf,rs,rr)
                if rr['loss']<record['loss']:
                    df,ds,dl,dr=evaluate(r,candidate,low,args.seed,objective)
                    trial.update(dynamic_loss=dr['loss'],actual_dynamic_decrease=record['loss']-dr['loss'],dynamic_s=dr['seconds'])
                    save_flow(output/f'update_{iteration:02d}/trial_{alpha:g}_dynamic',candidate,df,ds,dr)
                    if dr['loss']<record['loss']:
                        accepted=True;trial['accepted']=True
                        save_flow(output/f'update_{iteration:02d}/after',candidate,df,ds,dr,step_source_gradient_N0=gn.cpu(),delta_N0=delta.cpu())
                trial.setdefault('accepted',False)
            except Exception as exc:
                trial.update(accepted=False,error=str(exc));summary['failures'].append(dict(iteration=iteration,alpha=alpha,traceback=traceback.format_exc()))
            entry['trials'].append(trial);atomic_json(output/'summary.json',summary)
            print('line search',iteration,trial,flush=True)
            if accepted:break
        entry['status']='accepted' if accepted else 'no_actual_descent'
        if not accepted:
            with torch.no_grad():model.logits.copy_(old)
            summary['failures'].append('No candidate decreased both replay and dynamic losses');break
        entry['after']=trial['dynamic_loss'];atomic_json(output/'summary.json',summary)
    final=model().detach();torch.save(dict(r=r.cpu(),initial=n0.cpu(),optimized=final.cpu(),k=k.cpu(),C2=bk.C2),output/'final_initial.pt')
    summary['accepted_updates']=sum(x['status']=='accepted' for x in history)
    summary['optimization_status']='complete' if summary['accepted_updates']>=3 else 'insufficient_effective_updates'
    atomic_json(output/'summary.json',summary)
    if not args.skip_high:
        cross_validate(output,r,n0,final,k,bk,config,objective,args.seeds,summary)
    summary['status']='complete';atomic_json(output/'summary.json',summary)
    return summary

def cross_validate(output,r,n0,final,k,bk,config,objective,seeds,summary):
    gauss=formal_module('quadrature').gauss_spectra
    for samples in (100000,500000):
        for seed in seeds:
            pair=[]
            for name,n in (('initial',n0),('optimized',final)):
                directory=output/f'cross_mc{samples}_seed{seed}_{name}'
                if (directory/'record.json').exists():
                    rec=json.loads((directory/'record.json').read_text());pair.append(rec);continue
                cfg=replace(bk,MCINTPOINTS=samples)
                f,s,l,rec=evaluate(r,n,cfg,seed,objective)
                rec['physical']=physical_audit(r,f.N,k,s,f.y,config)
                print('Independent formal Gauss24/40 audit',samples,seed,name,flush=True)
                begin=time.perf_counter()
                logs=f.N.cpu().clamp_min(1e-300).log().numpy()
                g24=gauss(r.cpu().numpy(),logs,k.cpu().numpy(),taper=tuple(config['fourier']['taper']),order=24)
                g40=gauss(r.cpu().numpy(),logs,k.cpu().numpy(),taper=tuple(config['fourier']['taper']),order=40)
                t24=torch.from_numpy(g24).to(r.device);t40=torch.from_numpy(g40).to(r.device)
                a24=physical_audit(r,f.N,k,t24,f.y,config);a40=physical_audit(r,f.N,k,t40,f.y,config)
                rec.update(formal_Gauss24=a24,formal_Gauss40=a40,formal_audit_s=time.perf_counter()-begin,
                    Gauss24_vs40_max_abs=float(np.max(abs(g24-g40))),Filon_vs_Gauss40_max_abs=float((s-t40).abs().max()),
                    formal_Gauss40_loss=float(objective.loss(t40)[0]),
                    confirmed_negative_points=int(((g40+3*abs(g24-g40))<0).sum()))
                save_flow(directory,n,f,s,rec)
                np.savez_compressed(directory/'formal_spectra.npz',k=k.cpu().numpy(),y=f.y.cpu().numpy(),Gauss24=g24,Gauss40=g40)
                pair.append(rec);print('cross validated',samples,seed,name,rec['loss'],flush=True)
            result=dict(samples=samples,seed=seed,initial_loss=pair[0]['loss'],optimized_loss=pair[1]['loss'],
                initial_formal_loss=pair[0]['formal_Gauss40_loss'],optimized_formal_loss=pair[1]['formal_Gauss40_loss'],
                passed=pair[1]['loss']<pair[0]['loss'] and pair[1]['formal_Gauss40_loss']<pair[0]['formal_Gauss40_loss'])
            regressions=[]
            for before,after in zip(pair[0]['formal_Gauss40']['all_output_slices'],pair[1]['formal_Gauss40']['all_output_slices']):
                for key in ('nonpositive','below_formal_floor','rising_intervals','strict_decrease_violations'):
                    if after[key]>before[key]:regressions.append(dict(y=after['y'],metric=key,before=before[key],after=after[key]))
                if after['minimum']<before['minimum'] and before['minimum']<0:
                    regressions.append(dict(y=after['y'],metric='negative_minimum',before=before['minimum'],after=after['minimum']))
            cap=config['model']['gamma_cap']
            optimized=pair[1]['formal_Gauss40']
            result.update(physical_metrics_regressions=regressions,
                physical_accepted=pair[1]['formal_Gauss24']['formal_positivity_pass'] and optimized['formal_positivity_pass']
                and optimized['original_formal_monotonicity']['passed']
                and all(v['strict_decrease_violations']==0 and v['rising_intervals']==0 for v in optimized['all_output_slices'])
                and optimized['initial_monotonicity_violations']==0 and optimized['initial_gamma_min']>=0
                and optimized['initial_gamma_max']<=cap)
            result['losses_improved']=result['passed']
            result['passed']=result['losses_improved'] and not regressions
            summary['high_budget']=[v for v in summary['high_budget'] if (v['samples'],v['seed'])!=(samples,seed)]
            summary['high_budget'].append(result)
            failure=dict(high_budget_worsened_or_equal=result)
            if not result['passed'] and failure not in summary['failures']:summary['failures'].append(failure)
            atomic_json(output/'summary.json',summary)
    summary['high_budget_improved_all']=all(x['passed'] for x in summary['high_budget'])
    summary['high_budget_physical_accepted_all']=all(x['physical_accepted'] for x in summary['high_budget'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',default=str(DEFAULT_INPUT));p.add_argument('--output',default=str(DEFAULT_OUTPUT))
    p.add_argument('--updates',type=int,default=3);p.add_argument('--seed',type=int,default=7);p.add_argument('--seeds',nargs='+',type=int,default=[7,59])
    p.add_argument('--steps',type=float,nargs='+',default=[.1,.03,.01,.003,.001,.0003,.0001,.00003,.00001,.000003,.000001,.0000003,.0000001]);p.add_argument('--continue-line-search',action='store_true');p.add_argument('--skip-high',action='store_true');p.add_argument('--prepare-only',action='store_true');p.add_argument('--cross-only',action='store_true');a=p.parse_args()
    if a.updates not in (3,4,5):p.error('Experimental scope requires 3 to 5 updates')
    try:
        if a.prepare_only or a.cross_only:
            output=Path(a.output);output.mkdir(parents=True,exist_ok=True)
            torch.set_default_dtype(torch.float64);torch.set_num_threads(4)
            r,n,k,bk,config=load_input(Path(a.input),output)
            objective=SpectralObjective(r,k,config,output)
            if a.cross_only:
                final=torch.load(output/'final_initial.pt',weights_only=False)['optimized'].cuda()
                summary=json.loads((output/'summary.json').read_text())
                cross_validate(output,r,n,final,k,bk,config,objective,a.seeds,summary)
                summary['status']='complete';atomic_json(output/'summary.json',summary)
        else:optimize(a)
    except Exception:
        Path(a.output).mkdir(parents=True,exist_ok=True);(Path(a.output)/'failure.txt').write_text(traceback.format_exc());raise
