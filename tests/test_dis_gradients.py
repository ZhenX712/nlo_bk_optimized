from dataclasses import replace

import pytest
import torch

from nlo_torch.numerics.integration import vegas,tensor_gauss_legendre
from nlo_torch.numerics.quadrature_replay import QuadratureTape
from nlo_torch.dipole.table import DipoleTable
from nlo_torch.dis.config import DISConfig,DISOrder,Quark,QuarkType,RunningCouplingIRScheme,NcScheme
from nlo_torch.dis.differentiable import make_dis_replay,structure_function_differentiable


@pytest.mark.parametrize('kind',['vegas','gauss'])
def test_quadrature_capture_and_conditional_gradient(kind):
    parameter=torch.tensor([.2,-.4],dtype=torch.float64,requires_grad=True)
    bounds=parameter.new_tensor([[0.,1.],[0.,1.]])
    function=lambda x:torch.sigmoid(parameter[0]+parameter[1]*x[:,0]+x[:,1].square())
    def integrate():
        if kind=='vegas':
            return vegas(function,bounds,samples_per_iteration=64,max_iterations=3,min_iterations=3,seed=22)
        return tensor_gauss_legendre(function,bounds,points=12)
    tape=QuadratureTape()
    with torch.no_grad(),tape.activate():
        baseline=integrate()
    with tape.activate(replay=True):
        actual=integrate()
    assert torch.equal(baseline.value,actual.value)
    grad,=torch.autograd.grad(actual.value,parameter)
    d=parameter.new_tensor([.3,-.7])
    with torch.no_grad():
        original=parameter.clone()
        parameter.copy_(original+1e-5*d)
        with tape.activate(replay=True):
            plus=integrate().value
        parameter.copy_(original-1e-5*d)
        with tape.activate(replay=True):
            minus=integrate().value
        parameter.copy_(original)
    torch.testing.assert_close((grad*d).sum(),(plus-minus)/2e-5,rtol=1e-7,atol=1e-10)


@pytest.mark.parametrize('order',[DISOrder.LO,DISOrder.NLO])
def test_dis_original_forward_and_full_table_vjp(order):
    torch.set_num_threads(1)
    r=torch.logspace(-6,3,31,dtype=torch.float64)
    y=torch.tensor([0.,.2],dtype=r.dtype)
    n=.8*(-torch.expm1(-.04*r*r*torch.log(1/(.241*r)+torch.e)))
    amplitudes=torch.stack((n,n*1.01)).requires_grad_()
    table=DipoleTable(r,y,amplitudes,.01)
    q2,xbj=r.new_tensor(1.),r.new_tensor(.009)
    config=DISConfig(order=order,maxr=5.,maxeval=64,quarks=(Quark(QuarkType.C),))
    plan=make_dis_replay(table,q2,xbj,config,quadrature_points=8,batch_size=32,seed=22)
    plan=plan.to(r.device)
    result,_=structure_function_differentiable(table,q2,xbj,replay=plan)
    torch.testing.assert_close(result.value,plan.baseline,rtol=2e-13,atol=1e-15)
    grad,=torch.autograd.grad(result.value,amplitudes)
    assert grad.dtype is torch.float64 and bool(torch.isfinite(grad).all())
    for call in plan.tape.calls:
        for iteration in call.iterations:
            assert all(x.dtype is torch.float64 and w.dtype is torch.float64 for x,w in iteration.batches)
    generator=torch.Generator().manual_seed(22)
    for _ in range(3):
        d=amplitudes.detach()*(1-amplitudes.detach())*torch.randn(amplitudes.shape,generator=generator,dtype=r.dtype)
        expected=(grad*d).sum()
        for eps in (1e-4,5e-5):
            with torch.no_grad():
                plus,_=structure_function_differentiable(DipoleTable(r,y,amplitudes+eps*d,.01),q2,xbj,replay=plan)
                minus,_=structure_function_differentiable(DipoleTable(r,y,amplitudes-eps*d,.01),q2,xbj,replay=plan)
            actual=(plus.value-minus.value)/(2*eps)
            torch.testing.assert_close(expected,actual,rtol=3e-5,atol=1e-9)
    with pytest.raises(ValueError,match='configuration'):
        structure_function_differentiable(table,q2,xbj,replace(config,C2_alpha=2.),replay=plan)


@pytest.mark.parametrize('scheme',[NcScheme.FiniteNC,NcScheme.LargeNC])
def test_default_light_charm_nlo_smooth_coupling(scheme):
    torch.set_num_threads(1)
    r=torch.logspace(-6,3,31,dtype=torch.float64)
    y=torch.tensor([0.,.2],dtype=r.dtype)
    n=.8*(-torch.expm1(-.04*r*r*torch.log(1/(.241*r)+torch.e)))
    amplitudes=torch.stack((n,n*1.01)).requires_grad_()
    q2,xbj=r.new_tensor(1.),r.new_tensor(.009)
    config=DISConfig(order=DISOrder.NLO,maxr=30.,maxeval=128,nc_scheme=scheme,
                     rc_ir_scheme=RunningCouplingIRScheme.SMOOTH)
    plan=make_dis_replay(DipoleTable(r,y,amplitudes,.01),q2,xbj,config,
                         quadrature_points=12,batch_size=128,seed=22)
    actual,_=structure_function_differentiable(DipoleTable(r,y,amplitudes,.01),q2,xbj,replay=plan)
    torch.testing.assert_close(actual.value,plan.baseline,rtol=2e-13,atol=1e-15)
    grad,=torch.autograd.grad(actual.value,amplitudes)
    assert grad.dtype is torch.float64 and bool(torch.isfinite(grad).all())
    d=amplitudes.detach()*(1-amplitudes.detach())*torch.sin(r.log())[None,:]
    expected=(grad*d).sum()
    for eps in (1e-4,5e-5):
        with torch.no_grad():
            plus,_=structure_function_differentiable(DipoleTable(r,y,amplitudes+eps*d,.01),q2,xbj,replay=plan)
            minus,_=structure_function_differentiable(DipoleTable(r,y,amplitudes-eps*d,.01),q2,xbj,replay=plan)
        torch.testing.assert_close(expected,(plus.value-minus.value)/(2*eps),rtol=5e-5,atol=1e-9)
