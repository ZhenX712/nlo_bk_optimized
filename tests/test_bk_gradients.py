"""Discrete FP64 acceptance tests. Central differences are validation only."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pytest
import torch

from nlo_torch.bk.config import BKConfig, RunningCouplingLO, RunningCouplingNLO, ResummationCoupling
from nlo_torch.bk.differentiable import derivative_components, solve_bk_differentiable, rk2_step
from nlo_torch.bk.evolution import _evolution_interpolators, _bk_steps
from nlo_torch.bk.shared import SharedNLOState
from nlo_torch.bk.autograd_kernels import modules
from nlo_torch.custom_kernels.bk.k1.extension import k1_fixed_integrals64_cuda
from nlo_torch.custom_kernels.bk.k2_kf.extension import bk_nlo_shared_estimates64_cuda
from nlo_torch.dipole.table import DipoleTable
from nlo_torch.numerics.interpolation import LogLogSpline

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason='FP64 CUDA required')


def case(**options):
    r = torch.logspace(-6,3,31,device='cuda',dtype=torch.float64)
    # Interior amplitudes avoid the mathematically nondifferentiable N=1 cap.
    n = .8*(-torch.expm1(-.04*r*r*torch.log(1/(.241*r)+torch.e)))
    config = replace(BKConfig(RPOINTS=30,MCINTPOINTS=256,SHARED_TRAIN_POINTS=128,
                              SHARED_TRAIN_ROUNDS=1),**options)
    state = SharedNLOState(seed=22)
    with torch.no_grad():
        state.ensure_grid(r[1:],r,_evolution_interpolators(n,r,config)[1],config)
    return r,n,config,state.prepared


def directions(r,n):
    generator = torch.Generator(device=r.device).manual_seed(314159)
    scale = n*(1-n)
    for _ in range(3):
        yield scale*torch.randn(n.shape,generator=generator,device=r.device,dtype=n.dtype)
    for radius in (1e-3,1.,100.):
        d = torch.zeros_like(n)
        i = (r.log()-torch.tensor(radius,device=r.device).log()).abs().argmin()
        d[i] = scale[i]
        yield d


def check_directional(function,n,r,*,rtol=3e-4,atol=3e-9):
    n = n.detach().requires_grad_()
    value = function(n)
    grad, = torch.autograd.grad(value,n)
    assert grad.dtype is torch.float64 and bool(torch.isfinite(grad).all())
    for d in directions(r,n.detach()):
        expected = (grad*d).sum().item()
        # Multiple epsilons expose roundoff/cut crossings; require the two finest
        # estimates to agree with the analytic derivative within the stated bound.
        estimates = []
        for eps in (2e-4,1e-4,5e-5):
            with torch.no_grad():
                fd = ((function(n+eps*d)-function(n-eps*d))/(2*eps)).item()
            estimates.append(fd)
        for actual in estimates[-2:]:
            assert abs(actual-expected)<=atol+rtol*abs(expected), (expected,estimates)


def test_production_directory_is_untouched():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root/'results/production_sha256.json').read_text())
    assert {str(f.relative_to(root)) for f in (root/'torch_nlo_clean').rglob('*') if f.is_file()}==set(manifest)
    assert all(hashlib.sha256((root/f).read_bytes()).hexdigest()==sha for f,sha in manifest.items())


def test_log_zero_forward_and_gradient():
    r = torch.logspace(-3,2,9,dtype=torch.float64)
    n = torch.tensor([0.,-1.,0.,.01,.1,.5,1.,1.,1.],dtype=torch.float64,requires_grad=True)
    spline = LogLogSpline(r,n)
    expected = torch.where(n>0,n,torch.full_like(n,torch.exp(torch.tensor(-40.,dtype=n.dtype))))
    torch.testing.assert_close(spline(r),expected,rtol=2e-14,atol=1e-30)
    spline(r).sum().backward()
    assert bool(torch.isfinite(n.grad).all())
    assert bool((n.grad[:3]==0).all())


def test_tridiagonal_implicit_vjp():
    from nlo_torch.numerics.interpolation import _TridiagonalSolve
    generator=torch.Generator().manual_seed(22)
    off=(.1*torch.randn(8,generator=generator,dtype=torch.float64)).requires_grad_()
    diag=(2+torch.rand(9,generator=generator,dtype=torch.float64)).requires_grad_()
    rhs=torch.randn(9,generator=generator,dtype=torch.float64,requires_grad=True)
    matrix=torch.diag(diag)+torch.diag(off,1)+torch.diag(off,-1)
    expected=torch.linalg.solve(matrix,rhs)
    actual=_TridiagonalSolve.apply(off,diag,rhs)
    torch.testing.assert_close(actual,expected,rtol=1e-14,atol=1e-14)
    assert torch.autograd.gradcheck(_TridiagonalSolve.apply,(off,diag,rhs))


def test_spline_forward_matches_protected_source():
    # Execute read-only source text rather than importing into the protected
    # directory, which could create a __pycache__ there.
    root=Path(__file__).resolve().parents[1]
    source=root/'torch_nlo_clean/src/nlo_torch/numerics/interpolation.py'
    namespace={'__name__':'protected_spline_reference'}
    exec(compile(source.read_text(),str(source),'exec'),namespace)
    r=torch.logspace(-6,3,31,dtype=torch.float64)
    n=.8*(-torch.expm1(-.04*r*r*torch.log(1/(.241*r)+torch.e)))
    n[:2]=torch.tensor([0.,-1.],dtype=n.dtype)
    original=namespace['LogLogSpline'](r,n)
    current=LogLogSpline(r,n)
    for field in ('a','b','c','d'):
        assert torch.equal(getattr(original._spline,field),getattr(current._spline,field))
    assert torch.equal(original(r),current(r))


def test_cuda_forward_source_prefixes_are_production():
    root=Path(__file__).resolve().parents[1]
    for path in ('k1/native64.cu','k2_kf/shared.cu'):
        original=(root/'torch_nlo_clean/src/nlo_torch/custom_kernels/bk'/path).read_text()
        generated=(root/'src/nlo_torch/custom_kernels/bk'/Path(path).parent/'autograd64.cu').read_text()
        assert generated.startswith(original[:original.index('PYBIND11_MODULE')])


@CUDA
@pytest.mark.parametrize('part',range(4),ids=['K1','K2','Kf','RHS'])
def test_components_reference_and_directional(part):
    r,n,c,p = case()
    n.requires_grad_()
    logc = r.new_tensor(.17,requires_grad=True)
    kwargs = dict(log_c2=logc,radial_order=3,angular_order=8)
    a = derivative_components(r,n,c,p,**kwargs)[part]
    b = derivative_components(r,n,c,p,backend='reference',**kwargs)[part]
    torch.testing.assert_close(a,b,rtol=2e-10,atol=2e-12)
    seed = torch.cos(r.log())
    ga = torch.autograd.grad((a*seed).sum(),(n,logc),retain_graph=True)
    gb = torch.autograd.grad((b*seed).sum(),(n,logc))
    for x,y in zip(ga,gb):
        torch.testing.assert_close(x,y,rtol=2e-8,atol=2e-9)
    assert a[0].item()==0
    f = lambda initial: (derivative_components(r,initial,c,p,**kwargs)[part]*seed).sum()
    check_directional(f,n,r)
    eps = 1e-5
    with torch.no_grad():
        fp = (derivative_components(r,n,c,p,**{**kwargs,'log_c2':logc+eps})[part]*seed).sum()
        fm = (derivative_components(r,n,c,p,**{**kwargs,'log_c2':logc-eps})[part]*seed).sum()
    assert abs(((fp-fm)/(2*eps)).item()-ga[1].item())<2e-8


@CUDA
@pytest.mark.parametrize('nf,active,lo,parentres,parentnlo,sym,placements',[
    (0,False,False,False,False,True,False),
    (3,False,True,True,True,False,False),
    (4,False,False,True,False,True,True),
    (5,True,True,False,True,True,True),
])
def test_physics_variants(nf,active,lo,parentres,parentnlo,sym,placements):
    r,n,c,p = case(NF=nf,ACTIVE_NF=active,
        RC_LO=RunningCouplingLO.PARENT_LO if lo else RunningCouplingLO.BALITSKY_LO,
        RESUM_RC=ResummationCoupling.RESUM_RC_PARENT if parentres else ResummationCoupling.RESUM_RC_SMALLEST,
        RC_NLO=RunningCouplingNLO.PARENT_NLO if parentnlo else RunningCouplingNLO.SMALLEST_NLO,
        SYMMETRIZE_Z_Z2_INTEGRATION=sym,SHARED_ALL_PLACEMENTS=placements)
    n.requires_grad_()
    logc = r.new_tensor(.23,requires_grad=True)
    a = derivative_components(r,n,c,p,log_c2=logc,radial_order=2,angular_order=4)
    b = derivative_components(r,n,c,p,log_c2=logc,radial_order=2,angular_order=4,backend='reference')
    for part in (0,1,2):
        torch.testing.assert_close(a[part],b[part],rtol=1e-9,atol=1e-12)
        ga = torch.autograd.grad(a[part].sum(),(n,logc),retain_graph=True)
        gb = torch.autograd.grad(b[part].sum(),(n,logc),retain_graph=True)
        for x,y in zip(ga,gb):
            torch.testing.assert_close(x,y,rtol=3e-8,atol=1e-8)


@CUDA
@pytest.mark.parametrize('c2',[.01,1.,2.3,17.2])
def test_forward_matches_unwrapped_production(c2):
    r,n,c,p = case(C2=c2)
    a = derivative_components(r,n,c,p)
    ns,ss = _evolution_interpolators(n,r,c)
    b1 = k1_fixed_integrals64_cuda(r[1:],ns,r,c)
    btotal,_,b2,bf,_ = bk_nlo_shared_estimates64_cuda(r[1:],r,ss,p,c)
    for x,y in ((a[0][1:],b1),(a[1][1:],b2),(a[2][1:],bf),(a[3][1:],b1+btotal)):
        assert torch.equal(x,y)


@CUDA
def test_one_rk2_step():
    r,n,c,p = case()
    rhs = lambda x: derivative_components(r,x,c,p,radial_order=2,angular_order=4)[3]
    weights = torch.cos(r.log())
    check_directional(lambda x:(rk2_step(x,.02,rhs)*weights).sum(),n,r,atol=1e-8)


@CUDA
@pytest.mark.parametrize('method',['fixed','adaptive'])
def test_full_evolution_replay_and_checkpoint(method):
    r,n,c,p = case(DE_SOLVER_STEP=.1)
    n.requires_grad_()
    kwargs = dict(method=method,radial_order=2,angular_order=4)
    result = solve_bk_differentiable(r,n,c,.2,22,**kwargs)
    direct = solve_bk_differentiable(r,n,c,.2,22,replay=result.replay,checkpoint_steps=False)
    assert torch.equal(result.N,direct.N)
    ga, = torch.autograd.grad(result.N[-1].sum(),n)
    gb, = torch.autograd.grad(direct.N[-1].sum(),n)
    torch.testing.assert_close(ga,gb,rtol=3e-12,atol=3e-12)
    assert torch.equal(result.N[:,0],n[0].expand_as(result.N[:,0]))
    assert bool(((result.N>=0)&(result.N<=1)).all())
    weights = torch.cos(r.log())
    f = lambda x:(solve_bk_differentiable(r,x,c,.2,22,replay=result.replay).N[-1]*weights).sum()
    check_directional(f,n,r,atol=2e-8)


@CUDA
def test_adaptive_matches_production_trajectory():
    r,n,c,p = case(DE_SOLVER_STEP=.1)
    # Production K1 orders are precisely 8x24.
    result = solve_bk_differentiable(r,n,c,.2,22,method='adaptive')
    class FrozenState(SharedNLOState):
        def estimate(self,parents,grid,spline,config):
            return bk_nlo_shared_estimates64_cuda(parents,grid,spline,
                        result.replay.epochs[self.epoch].prepared,config)[0]
    table = DipoleTable(r,r.new_zeros(1),n[None],.01)
    for table in _bk_steps(table,.2,c,seed=22,shared_state=FrozenState(seed=22)):
        pass
    torch.testing.assert_close(result.N,table.N,rtol=1e-13,atol=2e-15)


@CUDA
def test_uv_cancellation_and_equal_geometry():
    r,n,c,_ = case(SHARED_TRAIN_ROUNDS=0)
    points = r.new_tensor([[.5,.5,1/6,5/6,0,0],[.51,.51,1/6,5/6,0,0]])
    edges = torch.linspace(0,1,33,device=r.device,dtype=r.dtype).expand(4,-1).contiguous()
    p = modules()[1].prepare(points,edges,-14.,14.,True,False,c.NF,c.NC)
    assert bool(torch.isfinite(p).all())
    # Constant S makes the Kf differences vanish exactly while its VJP remains defined.
    n = torch.full_like(n,.2,requires_grad=True)
    a = derivative_components(r,n,c,p,radial_order=2,angular_order=4)
    b = derivative_components(r,n,c,p,radial_order=2,angular_order=4,backend='reference')
    assert a[2].abs().max().item()<1e-15
    for part in (1,2):
        ga, = torch.autograd.grad(a[part].sum(),n,retain_graph=True)
        gb, = torch.autograd.grad(b[part].sum(),n,retain_graph=True)
        torch.testing.assert_close(ga,gb,rtol=1e-9,atol=2e-10)


@CUDA
def test_saturation_and_zero_initial_amplitudes_are_finite():
    r,n,c,p = case()
    n = n.clone()
    n[:3],n[-5:] = 0.,1.
    n.requires_grad_()
    outputs = derivative_components(r,n,c,p,radial_order=2,angular_order=4)
    outputs[3].sum().backward()
    assert all(bool(torch.isfinite(x).all()) for x in (*outputs,n.grad))


@CUDA
@pytest.mark.parametrize('method',['fixed','adaptive'])
def test_log_c2_full_evolution(method):
    r,n,c,_=case(DE_SOLVER_STEP=.1)
    logc=r.new_tensor(.13,requires_grad=True)
    result=solve_bk_differentiable(r,n,c,.2,22,method=method,log_c2=logc,radial_order=2,angular_order=4)
    weights=torch.cos(r.log())
    g,=torch.autograd.grad((result.N[-1]*weights).sum(),logc)
    with torch.no_grad():
        plus=solve_bk_differentiable(r,n,c,.2,22,replay=result.replay,log_c2=logc+1e-5)
        minus=solve_bk_differentiable(r,n,c,.2,22,replay=result.replay,log_c2=logc-1e-5)
        fd=((plus.N[-1]-minus.N[-1])*weights).sum()/2e-5
    torch.testing.assert_close(g,fd,rtol=2e-5,atol=2e-8)


@CUDA
def test_571_grid_vjp_reference():
    from nlo_torch.bk import autograd_kernels as kernels
    from nlo_torch.bk.gradient_reference import k1_reference,k2_kf_reference
    r=torch.logspace(-6,3,571,device='cuda',dtype=torch.float64)
    n=(.8*(-torch.expm1(-.04*r*r*torch.log(1/(.241*r)+torch.e)))).requires_grad_()
    config=BKConfig(RPOINTS=570,MCINTPOINTS=256,SHARED_TRAIN_ROUNDS=0)
    ns,ss=_evolution_interpolators(n,r,config)
    state=SharedNLOState(seed=22)
    with torch.no_grad():
        state.ensure_grid(r[1:],r,ss,config)
    parents=r[torch.tensor([1,100,300,400,570],device=r.device)]
    logc=r.new_tensor(.1,requires_grad=True)
    a=(kernels.k1(parents,r,ns,config,logc,3,8),
       *kernels.k2_kf(parents,state.prepared,ss,config,logc)[1:])
    b=(k1_reference(parents,r,ns,config,logc,3,8),
       *k2_kf_reference(parents,state.prepared,ss,config,logc)[1:])
    for x,y in zip(a,b):
        torch.testing.assert_close(x,y,rtol=2e-9,atol=2e-12)
        ga=torch.autograd.grad(x.sum(),(n,logc),retain_graph=True)
        gb=torch.autograd.grad(y.sum(),(n,logc),retain_graph=True)
        for u,v in zip(ga,gb):
            torch.testing.assert_close(u,v,rtol=2e-8,atol=2e-8)

