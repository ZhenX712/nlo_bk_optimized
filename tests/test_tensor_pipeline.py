"""End-to-end Tensor initial state; network execution remains acceptance-gated."""
import pytest
import torch

from nlo_torch.bk.config import BKConfig
from nlo_torch.bk.differentiable import solve_bk_differentiable
from nlo_torch.dis.config import DISConfig,DISOrder,Quark,QuarkType
from nlo_torch.dis.differentiable import make_dis_replay,structure_function_differentiable
from nlo_torch.numerics.momentum_differentiable import make_filon_plan,fourier_bessel_differentiable


@pytest.mark.skipif(not torch.cuda.is_available(),reason='FP64 CUDA required')
def test_initial_tensor_bk_filon_nlo_dis_gradient():
    r=torch.logspace(-6,3,31,device='cuda',dtype=torch.float64)
    initial=(.8*(-torch.expm1(-.04*r*r*torch.log(1/(.241*r)+torch.e)))).requires_grad_()
    bk=BKConfig(RPOINTS=30,MCINTPOINTS=128,SHARED_TRAIN_POINTS=128,SHARED_TRAIN_ROUNDS=1)
    flow=solve_bk_differentiable(r,initial,bk,.2,22,step_size=.05,radial_order=2,angular_order=4)
    q2,xbj=r.new_tensor(1.),r.new_tensor(.009)
    dis=DISConfig(order=DISOrder.NLO,maxr=5.,maxeval=64,quarks=(Quark(QuarkType.C),))
    dis_plan=make_dis_replay(flow,q2,xbj,dis,quadrature_points=8,batch_size=32)
    k=r.new_tensor([.1,1.,10.])
    filon_plan=make_filon_plan(r,k,panels=128)
    def loss(result):
        cross,_=structure_function_differentiable(result,q2,xbj,replay=dis_plan)
        momentum=fourier_bessel_differentiable(r,result.N[-1],k,plan=filon_plan)
        return cross.value+.001*torch.log1p(momentum.square()).sum()
    value=loss(flow)
    grad,=torch.autograd.grad(value,initial)
    assert grad.dtype is torch.float64 and bool(torch.isfinite(grad).all())
    generator=torch.Generator(device=r.device).manual_seed(22)
    d=initial.detach()*(1-initial.detach())*torch.randn(initial.shape,device=r.device,dtype=r.dtype,generator=generator)
    expected=(grad*d).sum()
    for eps in (1e-4,5e-5):
        with torch.no_grad():
            plus=solve_bk_differentiable(r,initial+eps*d,bk,.2,22,replay=flow.replay)
            minus=solve_bk_differentiable(r,initial-eps*d,bk,.2,22,replay=flow.replay)
            actual=(loss(plus)-loss(minus))/(2*eps)
        torch.testing.assert_close(expected,actual,rtol=3e-4,atol=3e-8)
