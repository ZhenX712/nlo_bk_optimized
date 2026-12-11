import numpy as np
import pytest
import torch

from nlo_torch.numerics.momentum import fourier_bessel
from nlo_torch.numerics.momentum_differentiable import make_filon_plan,fourier_bessel_differentiable


@pytest.mark.parametrize('degree',[3,5,7])
def test_filon_definition_and_directions(degree):
    r=torch.logspace(-5,2,31,dtype=torch.float64)
    k=torch.tensor([.001,.1,1.,10.,100.],dtype=torch.float64)
    n=(.8*(-torch.expm1(-.04*r.square()*torch.log(1/(.241*r)+torch.e)))).requires_grad_()
    options=dict(panels=128,moment_order=24,spline_degree=degree)
    plan=make_filon_plan(r,k,**options)
    actual=fourier_bessel_differentiable(r,n,k,plan=plan)
    expected=fourier_bessel(r.numpy(),n.detach().numpy(),k.numpy(),**options)
    np.testing.assert_allclose(actual.detach().numpy(),expected,rtol=2e-8,atol=2e-10)
    seed=torch.tensor([.3,-.2,.1,.05,.01],dtype=r.dtype)
    grad,=torch.autograd.grad((actual*seed).sum(),n)
    assert bool(torch.isfinite(grad).all()) and grad.dtype is torch.float64
    generator=torch.Generator().manual_seed(22)
    for _ in range(3):
        direction=n.detach()*(1-n.detach())*torch.randn(n.shape,generator=generator,dtype=r.dtype)
        ad=(grad*direction).sum()
        estimates=[]
        for eps in (1e-4,5e-5):
            with torch.no_grad():
                plus=fourier_bessel_differentiable(r,n+eps*direction,k,plan=plan)
                minus=fourier_bessel_differentiable(r,n-eps*direction,k,plan=plan)
            fd=((plus-minus)*seed).sum()/(2*eps)
            estimates.append(fd)
            torch.testing.assert_close(ad,fd,rtol=2e-5,atol=2e-6)


def test_filon_default_8192_panel_forward():
    r=torch.logspace(-5,2,31,dtype=torch.float64)
    k=torch.tensor([.01,1.,50.],dtype=r.dtype)
    n=.8*(-torch.expm1(-.04*r.square()*torch.log(1/(.241*r)+torch.e)))
    actual=fourier_bessel_differentiable(r,n,k)
    expected=fourier_bessel(r.numpy(),n.numpy(),k.numpy())
    np.testing.assert_allclose(actual.numpy(),expected,rtol=2e-8,atol=2e-10)
