"""Archive actual before AND after gradients without proposing extra updates."""
import argparse,json,time
from pathlib import Path
import torch
from direct_initial_state_optimization import SpectralObjective,evaluate,atomic_json

def run(output):
    root=Path(output);torch.set_default_dtype(torch.float64);torch.set_num_threads(4)
    summary=json.loads((root/'summary.json').read_text());accepted=[x for x in summary['updates'] if x['status']=='accepted']
    physical=torch.load(root/'physical_input.pt',weights_only=False);r=physical['r'].cuda();k=physical['k'].cuda()
    config=json.loads((root/'input_provenance.json').read_text())['formal_config'];objective=SpectralObjective(r,k,config,root)
    records=[]
    for i,step in enumerate(accepted):
        folder=root/f"update_{step['iteration']:02d}/after";path=folder/'state.pt';state=torch.load(path,weights_only=False)
        if not state.get('gradient_at_after_initial_state',False) and 'gradient_N0' in state:
            state['step_source_gradient_N0']=state.pop('gradient_N0')
        source=None
        if i+1<len(accepted):
            other=root/f"update_{accepted[i+1]['iteration']:02d}/before"
            before=torch.load(other/'state.pt',weights_only=False)
            ap=torch.load(folder/'replay.pt',weights_only=False);bp=torch.load(other/'replay.pt',weights_only=False)
            same=(torch.equal(state['N0'],before['N0']) and torch.equal(state['NrY'],before['NrY'])
                  and ap.config==bp.config and ap.steps==bp.steps and ap.epochs.keys()==bp.epochs.keys()
                  and all(torch.equal(ap.epochs[e].prepared,bp.epochs[e].prepared) for e in ap.epochs))
            if same:
                grad=before['gradient_N0'];source=str(other.relative_to(root));metrics=dict(reused_exact_input_trajectory_and_geometry=True)
        if source is None:
            plan=torch.load(folder/'replay.pt',weights_only=False).to('cuda');n=state['N0'].cuda().requires_grad_();start=time.perf_counter()
            flow,spectra,loss,metrics=evaluate(r,n,plan.config,plan.seed,objective,replay=plan,gradient=True)
            grad,=torch.autograd.grad(loss,n);torch.cuda.synchronize()
            assert torch.equal(flow.N.detach().cpu(),state['NrY']),'After-gradient replay changed trajectory'
            metrics.update(full_forward_backward_peak_bytes=torch.cuda.max_memory_allocated(),forward_backward_s=time.perf_counter()-start,
                           trajectory_bitwise_equal=True)
            grad=grad.detach().cpu();source='recomputed_on_saved_after_replay'
        assert bool(torch.isfinite(grad).all()) and grad.dtype==torch.float64
        state.update(gradient_N0=grad,gradient_at_after_initial_state=True,gradient_evaluation_source=source)
        temporary=path.with_suffix('.tmp');torch.save(state,temporary);temporary.replace(path)
        item=dict(update=step['iteration'],gradient_at_after_initial_state=True,source=source,gradient_norm=float(grad.norm()),metrics=metrics)
        records.append(item);atomic_json(root/'after_gradients.json',records)
        old=json.loads((folder/'record.json').read_text());old['after_gradient']=item;atomic_json(folder/'record.json',old)
        print(item,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='results/experimental_gradient_optimization');args=parser.parse_args();run(args.output)
