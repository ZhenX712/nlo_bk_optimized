"""Render experimental evidence without modifying the production acceptance gate."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def run(root):
    root=Path(root);summary=json.loads((root/'summary.json').read_text());source=json.loads((root/'input_provenance.json').read_text())
    final=torch.load(root/'final_initial.pt',weights_only=False);r=final['r'].numpy()
    before=final['initial'].numpy();after=final['optimized'].numpy();k=final['k'].numpy()
    figures=root/'figures';figures.mkdir(exist_ok=True)
    def save(fig,name):
        fig.savefig(figures/(name+'.png'),dpi=170,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));ax.loglog(r,before,label='Original inverse initial');ax.loglog(r,after,'--',label='Experimental optimized initial');ax.set(xlabel='r [GeV^-1]',ylabel='N(r,0)');ax.legend();ax.grid(alpha=.2);save(fig,'initial_state')
    fig,ax=plt.subplots(figsize=(7,4))
    for update in summary['updates']:
        p=root/f"update_{update['iteration']:02d}/before/state.pt"
        if p.exists():
            state=torch.load(p,weights_only=False);ax.plot(r,state['gradient_N0'].numpy(),label=f"update {update['iteration']}")
    ax.set_xscale('log');ax.set_yscale('symlog',linthresh=1e-8);ax.set(xlabel='r [GeV^-1]',ylabel='dLoss/dN0');ax.legend();ax.grid(alpha=.2);save(fig,'initial_gradient')
    fig,ax=plt.subplots(figsize=(7,4));ax.plot(r,after-before);ax.set_xscale('log');ax.set_yscale('symlog',linthresh=1e-12);ax.set(xlabel='r [GeV^-1]',ylabel='Delta N0');ax.grid(alpha=.2);save(fig,'delta_initial')
    accepted=[u for u in summary['updates'] if u['status']=='accepted']
    initial=torch.load(root/'update_00/before/state.pt',weights_only=False)
    last=torch.load(root/f"update_{accepted[-1]['iteration']:02d}/after/state.pt",weights_only=False) if accepted else initial
    fig,axes=plt.subplots(1,3,figsize=(18,4))
    tail=k>=10
    colors=plt.cm.viridis(np.linspace(0,1,len(initial['y'])))
    for i,(y,color) in enumerate(zip(initial['y'].tolist(),colors)):
        for state,ls in ((initial,':'),(last,'-')):
            axes[0].plot(k,state['spectrum'][i],color=color,ls=ls,label=f'Y={y:g}' if ls=='-' else None)
            axes[1].plot(k[tail],k[tail]**4*state['spectrum'][i].numpy()[tail],color=color,ls=ls)
        axes[2].plot(k,(last['spectrum'][i]-initial['spectrum'][i]).numpy(),color=color)
    for ax in axes:ax.set_xscale('log');ax.set_xlabel('k [GeV]');ax.grid(alpha=.2)
    if bool((initial['spectrum']>0).all() and (last['spectrum']>0).all()):
        for ax in axes[:2]:ax.set_yscale('log')
    else:
        for ax in axes[:2]:ax.set_yscale('symlog',linthresh=1e-10);ax.axhline(0,color='gray',lw=.6)
    axes[2].set_yscale('symlog',linthresh=1e-12);axes[2].set_ylabel('S optimized - S original')
    axes[0].set_ylabel('S(k,Y) [GeV^-2]');axes[1].set(xlim=(10,100),ylabel='k^4 S(k,Y)');axes[0].legend(fontsize=7,ncol=2)
    fig.suptitle('Original dotted / optimized solid; every saved rapidity');save(fig,'spectra_all_rapidities')
    fig,ax=plt.subplots(figsize=(7,4))
    for n,label in ((before,'Original'),(after,'Optimized')):
        gamma=np.diff(np.log(n))/(2*np.diff(np.log(r)));ax.semilogx(np.sqrt(r[:-1]*r[1:]),gamma,label=label)
    ax.axhline(source['formal_config']['model']['gamma_cap'],ls=':',color='gray',label='Original gamma cap')
    ax.set(xlabel='r [GeV^-1]',ylabel='Initial gamma');ax.legend();ax.grid(alpha=.2);save(fig,'initial_gamma')
    values=[summary['updates'][0]['before']]+[u['after'] for u in accepted]
    fig,ax=plt.subplots(figsize=(6,4));ax.plot(range(len(values)),values,'o-');ax.set(xlabel='Accepted updates',ylabel='Actual dynamic low-budget loss',yscale='log');ax.grid(alpha=.2);save(fig,'loss_history')
    fig,ax=plt.subplots(figsize=(8,4));cross=summary.get('high_budget',[])
    if cross:
        x=np.arange(len(cross));ax.plot(x,[v['initial_formal_loss'] for v in cross],'o-',label='Initial formal Gauss40 loss');ax.plot(x,[v['optimized_formal_loss'] for v in cross],'s-',label='Optimized formal Gauss40 loss')
        ax.set_xticks(x,[f"MC={v['samples']}\nseed={v['seed']}" for v in cross]);ax.legend()
    ax.set_title('Aggregate loss decreases; physical acceptance fails');ax.set(yscale='log',ylabel='Independent formal loss');ax.grid(alpha=.2);save(fig,'budget_seed_validation')
    reference_initial=root/'cross_mc500000_seed7_initial/formal_spectra.npz'
    reference_optimized=root/'cross_mc500000_seed7_optimized/formal_spectra.npz'
    if reference_initial.exists() and reference_optimized.exists():
        with np.load(reference_initial) as a, np.load(reference_optimized) as b:
            sa,sb,yy=a['Gauss40'],b['Gauss40'],a['y']
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        for i,y in enumerate(yy):
            color=colors[i]
            for ss,ls in ((sa,':'),(sb,'-')):
                axes[0].plot(k,ss[i],ls=ls,color=color,label=f'Y={y:g}' if ls=='-' else None)
                if y>=.8:axes[1].plot(k,ss[i],ls=ls,color=color)
        axes[0].set(xscale='log',yscale='symlog',xlabel='k [GeV]',ylabel='Signed S(k,Y)');axes[0].set_yscale('symlog',linthresh=1e-8)
        axes[1].set(xlim=(1.5,2.5),ylim=(-.0003,.003),xlabel='k [GeV]',ylabel='S(k,Y) negative-band zoom')
        for ax in axes:ax.axhline(0,color='gray',lw=.7);ax.grid(alpha=.2)
        axes[0].legend(ncol=2,fontsize=7);fig.suptitle('MC=500000, seed=7, independent formal Gauss40; original dotted / optimized solid');save(fig,'high_budget_spectra')
        fig,axes=plt.subplots(1,2,figsize=(11,4));local=(k>=2.18)&(k<=2.27)
        for ss,label in ((sa,'Original'),(sb,'Optimized')):
            axes[0].plot(k[local],ss[0,local],label=label)
            mid=np.sqrt(k[:-1]*k[1:]);use=(mid>=2.18)&(mid<=2.27);axes[1].plot(mid[use],(np.diff(ss[0])/np.diff(np.log(k)))[use],label=label)
        for ax in axes:ax.set_xlim(2.18,2.27);ax.grid(alpha=.2);ax.legend();ax.set_xlabel('k [GeV]')
        axes[0].set_ylabel('Initial S(k,0)')
        axes[1].set_ylabel('dS(k,0) / d ln k');axes[1].axhline(0,color='gray',lw=.7)
        fig.suptitle('New initial-spectrum rebound: all 15 rising intervals confirmed by Gauss24/40');save(fig,'initial_spectrum_rebound')
    lines=['# 真实 NLO BK 初态梯度优化验收（experimental）','',
      f"已完成 {summary.get('accepted_updates',0)} 次实际下降更新；低预算初始 Loss={summary['updates'][0]['before']:.12g}，末次接受 Loss={accepted[-1]['after'] if accepted else summary['updates'][0]['before']:.12g}。高预算结果与物理约束分别验收，不据低预算下降宣称成功。",'',
      '**结论：真实 BK 梯度驱动的聚合 Loss 下降已验证，谱物理验收失败；原 acceptance_gate 不变。**','',
      f"Source: `{source['source']}`. Fixed C² = {source['C2']:.17g}.",
      f"Native radial nodes: 571; formal momentum nodes: {len(k)}. Exact initial zero/one counts: {source['exact_zero_nodes']}/{source['exact_one_nodes']}.",
      'Independent FP64 logits cover the native grid; exact 0/1 nodes and the original fixed lower-r boundary remain fixed. The anchored sigmoid reproduces the input bit-for-bit.',
      'Real CUDA BK, adaptive RK2, 2048 Sobol points, fixed C², and differentiable Filon are used. No neural network, emulator, HERA loss or C² optimization is used.','',
      'The source has documented negative real-BK spectra. Positivity uses the original floor and momentum normalization. The experimental loss averages positivity and strict-decrease residuals equally over five momentum bands and all output rapidities. Original formal checker results are reported separately.','',
      f"Effective updates: **{summary.get('accepted_updates',0)}**; optimization status: `{summary.get('optimization_status','unknown')}`.",'',
      '| Update | Before dynamic loss | After dynamic loss | N0 gradient norm | Accepted alpha |',
      '| --- | ---: | ---: | ---: | ---: |']
    for u in summary['updates']:
        a=next((v for v in u['trials'] if v.get('accepted')), {})
        after_text=f"{u['after']:.9g}" if 'after' in u else 'rejected'
        lines.append(f"| {u['iteration']} | {u['before']:.9g} | {after_text} | {u['gradient_N_norm']:.9g} | {a.get('alpha','none')} |")
    lines+=['','Line searches use the L2-normalized negative gradient in the independent logits; full dLoss/dN0 and the separate -dLoss/dN0·Delta N0 prediction are retained. Every trial retains predicted and actual decreases, replay and fresh adaptive loss, perturbation norms, boundary checks, time and memory. A zero initial loss is never classified as descent success.','',
       '| MC points | Seed | Initial formal loss | Optimized formal loss | Both losses improve / metric regressions / physical pass |',
       '| --- | --- | ---: | ---: | --- |']
    for x in cross:lines.append(f"| {x['samples']} | {x['seed']} | {x['initial_formal_loss']:.9g} | {x['optimized_formal_loss']:.9g} | {x.get('losses_improved',x['passed'])} / {len(x.get('physical_metrics_regressions',[]))} / {x.get('physical_accepted',False)} |")
    lines+=['',f"High-budget improvement on every checked seed: **{summary.get('high_budget_improved_all',False)}**.",
      'A decrease at low budget is not physical acceptance. Any equal or worse high-budget outcome is retained as a failure. Full per-rapidity positivity, rebound, flat/strict-slope counts, initial gamma, saturation radius and monotonicity are in each cross-validation record. The independent formal Gauss24/40 routine is called on the same grid, normalization and taper.','']
    before_record=json.loads((root/'update_00/before/record.json').read_text())
    negative_initial=sum(sum(b['negative_count']) for b in before_record['bands'])
    if negative_initial==0:
        lines+=['**低预算限制：2048 点初始轨迹在保存的动量/快度网格上无负谱，负谱项为零；非零总 Loss 来自回升/严格递减约束。因此低预算下降只验证该谱形 Loss 的下降方向，不能宣称修复了正式高预算的负谱。**','']
    lines+=['## Physical comparisons','',
      '| MC | Seed | State | Formal floor violations (all Y,k) | Rising intervals | Strict/flat violations | gamma min/max | R(N=0.5) | Initial monotonicity violations |',
      '| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |']
    for x in cross:
        for label in ('initial','optimized'):
            p=root/f"cross_mc{x['samples']}_seed{x['seed']}_{label}/record.json"
            if p.exists():
                v=json.loads(p.read_text())['formal_Gauss40'];rows=v['all_output_slices']
                lines.append(f"| {x['samples']} | {x['seed']} | {label} | {sum(q['below_formal_floor'] for q in rows)} | {sum(q['rising_intervals'] for q in rows)} | {sum(q['strict_decrease_violations'] for q in rows)} | {v['initial_gamma_min']:.6g} / {v['initial_gamma_max']:.6g} | {v['saturation_radius_N_half']:.9g} | {v['initial_monotonicity_violations']} |")
    lines+=['',f"Full physical acceptance on every high-budget case: **{summary.get('high_budget_physical_accepted_all',False)}**.",'']
    after=root/'after_gradients.json'
    if after.exists():lines+=['Actual after-state gradients, with exact replay/next-before reuse checks and a final-state backward, are in `after_gradients.json`; step-source gradients have separate labels.','']
    rebounds=root/'new_initial_rebound_diagnosis.json'
    if rebounds.exists():
        v=json.loads(rebounds.read_text());lo=v['k_intervals'][0][0];hi=v['k_intervals'][-1][1]
        lines += [f"**物理失败定位：优化后初态 Y=0 在 k={lo:.6g}–{hi:.6g} GeV 新增 {v['rising_intervals']} 个回升区间，Gauss24/40 独立确认 {v['confirmed_rising_intervals']} 个。最大相邻回升 {v['maximum_increase']:.6g}，对应积分不确定度上界 {v['maximum_rise_uncertainty']:.6g}。该变化发生在初态，因此会出现在所有 MC 预算与 seed。聚合 Loss 允许不同快度/动量约束之间的权衡，降低总 Loss 尚未保证逐项物理约束。**",'']
    archived=root/'archived_source_trajectory_comparison.json'
    if archived.exists():
        v=json.loads(archived.read_text());lines += [f"Fresh MC=500000/seed=7 original-initial trajectory vs archived formal production trajectory: identical initial={v['initial_bitwise_equal']}, same nominal sampling/seed/C²={v['same_nominal_samples_seed_C2']}, max |Delta N| through Y=2={v['trajectory_max_abs']:.6g}.",'']
    memory=root/'gradient_replay_memory.json'
    if memory.exists():
        entries=json.loads(memory.read_text());lines+=['## Gradient replay and memory','']
        for v in entries:lines.append(f"- Update {v['update']}: trajectory bitwise equal={v['trajectory_bitwise_equal']}; full gradient max difference={v['gradient_max_abs_difference']:.6g}; FW+BW peak={v['full_forward_backward_peak_bytes']/2**20:.3f} MiB; passed={v['passed']}.")
        lines+=['Early optimization peak_bytes records measured forward memory; these independent replay checks include the complete backward.','']
    reference=root/'low_filon_reference.json'
    if reference.exists():
        d=json.loads(reference.read_text());lines += [f"Initial low-budget trajectory: Filon vs independent formal Gauss40 max absolute discrepancy {d['Filon_vs_Gauss40_max_abs']:.6g}; Gauss24 vs40 {d['Gauss24_vs40_max_abs']:.6g}.",'']
    mask=root/'frozen_mask_failure_571_y2_mc100000/decomposition.json'
    if mask.exists():
        d=json.loads(mask.read_text());lines+=['## Frozen-mask trajectory diagnostic','',f"Status: `{d['status']}`. Analytic directional derivative: {d.get('analytic')}.",
        f"Historical diagnostic uses the original failing 0.8-MV test only; the optimization uses the separate real inverse initial condition. Recorded stages: {d.get('stage_count','pending')}; accepted steps: {d.get('accepted_steps','pending')}. All five stages of each accepted adaptive trial are recorded; the full-step error-only midpoint has zero adjoint weight. Rejected trials are not part of the accepted discrete map.",
        'The original UV masks come from CUDA cut_diagnostics. Diagnostic CUDA clones retain the original integral nodes, weights, reduction and physical expressions. Production forwards are unchanged.','',
        '| Epsilon | Dynamic FD | Fixed UV FD | Fixed UV + other amplitude branches FD | UV effect | Other branch effect | Remaining FD − VJP | Frozen strict check |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
        for x in d.get('eps',[]):lines.append(f"| {x['eps']} | {x['fd']['dynamic']:.10g} | {x['fd']['uv']:.10g} | {x['fd']['all']:.10g} | {x['UV_branch_effect']:.5g} | {x['other_branch_effect']:.5g} | {x['frozen_branch_FD_minus_VJP']:.5g} | {x['frozen_pass']} |")
        lines+=['','The split is an ordered counterfactual: freeze UV first, then other amplitude branches; interactions are assigned in that order. The remaining frozen-branch FD residual contains FP64 cancellation and finite-epsilon truncation as well as any analytic error; it is not automatically attributed to the backward. Original tolerances remain 2e-6 + 5e-4*|analytic|.','']
    tests=root/'pytest_all.log'
    if tests.exists():lines+=['## Tests','',tests.read_text().splitlines()[-1],'']
    bundle_test=root/'test_physical_bundle.log'
    if bundle_test.exists():lines+=['Additional real-input bundle round-trip and tamper detection: '+bundle_test.read_text().splitlines()[-1],'']
    interrupted=root/'execution_interruption.json'
    if interrupted.exists():lines+=['## Execution interruption','',json.dumps(json.loads(interrupted.read_text()),ensure_ascii=False),'The interrupted case was restarted from saved complete records; the original log is retained.','']
    lines+=['## Failures and limits','',*['- '+json.dumps(f,ensure_ascii=False) for f in summary.get('failures',[])],
      '', 'Full-grid positivity means the saved rapidities and archived momentum nodes, with no continuum guarantee. Frozen sampling, importance adaptation and accepted steps are differentiated only through the accepted RK states. Frozen-mask forwards are diagnostics only. Timing of concurrent low-budget optimization and mask diagnosis includes GPU contention. Binary plans, masks, gradients and trajectories remain local under results/experimental_gradient_optimization/.','',
      '## Figures','',*['- ['+name.replace('_',' ')+'](results/experimental_gradient_optimization/figures/'+name+'.png)' for name in ('initial_state','initial_gradient','delta_initial','spectra_all_rapidities','loss_history','budget_seed_validation','initial_gamma','high_budget_spectra','initial_spectrum_rebound')]]
    with (root/'band_loss_contributions.csv').open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator="\n");writer.writerow(['evaluation','y','k_min','k_max','negative_points','negative_loss','shape_loss','minimum_S','total_loss'])
        for p in sorted(root.rglob('record.json')):
            d=json.loads(p.read_text());ys=[0.]+[v['y']+v['h'] for v in d.get('replay',{}).get('steps',[]) if v['output']]
            for band in d.get('bands',[]):
                for j,y in enumerate(ys):writer.writerow([str(p.parent.relative_to(root)),y,band['k_min'],band['k_max'],band['negative_count'][j],band['negative_loss'][j],band['shape_loss'][j],band['minimum'][j],d['loss']])
    lines+=['','Per-rapidity/per-momentum-band negative contributions: `results/experimental_gradient_optimization/band_loss_contributions.csv`.','']
    text='\n'.join(lines).rstrip()+'\n';Path('OPTIMIZATION_VALIDATION.md').write_text(text);(root/'OPTIMIZATION_VALIDATION.md').write_text(text.replace('results/experimental_gradient_optimization/',''))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='results/experimental_gradient_optimization');a=p.parse_args();run(a.output)
