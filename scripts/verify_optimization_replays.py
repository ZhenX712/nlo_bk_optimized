"""Recompute accepted-update gradients and measure the full FW/BW memory peak."""
import argparse,json,time
from pathlib import Path
import torch
from direct_initial_state_optimization import SpectralObjective,evaluate,atomic_json

def run(output):
    output=Path(output);torch.set_default_dtype(torch.float64);torch.set_num_threads(4)
    summary=json.loads((output/'summary.json').read_text());config=json.loads((output/'input_provenance.json').read_text())['formal_config']
    data=torch.load(output/'physical_input.pt',weights_only=False);r=data['r'].cuda();k=data['k'].cuda()
    objective=SpectralObjective(r,k,config,output);records=[]
    for update in summary['updates']:
        if update['status']!='accepted':continue
        folder=output/f"update_{update['iteration']:02d}/before"
        state=torch.load(folder/'state.pt',weights_only=False);plan=torch.load(folder/'replay.pt',weights_only=False).to('cuda')
        n=state['N0'].cuda().requires_grad_();start=time.perf_counter()
        flow,spectra,loss,meta=evaluate(r,n,plan.config,plan.seed,objective,replay=plan,gradient=True)
        grad,=torch.autograd.grad(loss,n);torch.cuda.synchronize()
        original=state['gradient_N0'].cuda();max_abs=float((grad-original).abs().max())
        passed=torch.allclose(grad,original,atol=2e-8,rtol=1e-9) and torch.equal(flow.N.detach().cpu(),state['NrY'])
        record=dict(update=update['iteration'],full_forward_backward_peak_bytes=torch.cuda.max_memory_allocated(),
          reserved_peak_bytes=torch.cuda.max_memory_reserved(),seconds=time.perf_counter()-start,loss=float(loss.detach()),
          gradient_max_abs_difference=max_abs,trajectory_bitwise_equal=torch.equal(flow.N.detach().cpu(),state['NrY']),passed=bool(passed))
        records.append(record);atomic_json(output/'gradient_replay_memory.json',records)
        old=json.loads((folder/'record.json').read_text());old['replay_gradient_memory_validation']=record;atomic_json(folder/'record.json',old)
        print(record,flush=True)
        if not passed:raise AssertionError('Accepted update gradient or trajectory failed replay consistency')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='results/experimental_gradient_optimization');a=p.parse_args();run(a.output)
