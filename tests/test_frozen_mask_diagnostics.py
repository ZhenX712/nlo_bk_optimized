import torch
from dataclasses import replace
from nlo_torch.bk.config import BKConfig
from nlo_torch.bk.differentiable import solve_bk_differentiable
from nlo_torch.bk.frozen_mask_diagnostics import capture_stages,replay_stages

def test_frozen_all_stage_replay_and_direction(tmp_path):
    r=torch.logspace(-6,3,31,device='cuda',dtype=torch.float64)
    n=(.8*(-torch.expm1(-.04*r*r*torch.log(1/(.241*r)+torch.e)))).requires_grad_()
    c=BKConfig(RPOINTS=30,MCINTPOINTS=256,SHARED_TRAIN_POINTS=256,SHARED_TRAIN_ROUNDS=1)
    f=solve_bk_differentiable(r,n,c,.2,22,method='adaptive',radial_order=2,angular_order=4)
    w=torch.cos(r.log());g,=torch.autograd.grad((f.N[-1]*w).sum(),n)
    baseline,index=capture_stages(r,n.detach(),f.replay,tmp_path)
    assert torch.equal(baseline,f.N.detach())
    assert len(index)==5*len(f.replay.steps)
    d=n.detach()*(1-n.detach())*torch.sin(r.log())
    for freeze_other in (False,True):
        same,_=replay_stages(r,n.detach(),f.replay,tmp_path,freeze_other=freeze_other)
        assert torch.equal(same,baseline)
        plus,_=replay_stages(r,n.detach()+1e-4*d,f.replay,tmp_path,freeze_other=freeze_other)
        minus,_=replay_stages(r,n.detach()-1e-4*d,f.replay,tmp_path,freeze_other=freeze_other)
        fd=((plus[-1]-minus[-1])*w).sum()/2e-4
        torch.testing.assert_close(fd,g@d,atol=2e-6,rtol=5e-4)
