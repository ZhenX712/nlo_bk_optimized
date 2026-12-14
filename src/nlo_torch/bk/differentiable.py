"""Differentiable FP64 discrete BK flow with immutable quadrature replay.

Sampling adaptation, cut/clip branch decisions, and RK acceptance are piecewise
constant numerical decisions. Their derivatives are not part of this discrete VJP.
"""
from dataclasses import dataclass, field, replace, asdict
import hashlib
import math

import torch
from torch.autograd.function import once_differentiable

from nlo_torch.bk.config import BKConfig, IntegrationMethod
from nlo_torch.bk.evolution import _evolution_interpolators
from nlo_torch.bk.shared import SharedNLOState
from nlo_torch.bk import autograd_kernels
from nlo_torch.custom_kernels.bk.k1.extension import supports_native_k1_config


@dataclass
class FrozenEpoch:
    epoch: int
    points: torch.Tensor
    edges: torch.Tensor
    prepared: torch.Tensor

    def fingerprint(self):
        return hashlib.sha256(self.edges.cpu().numpy().tobytes()).hexdigest()


@dataclass(frozen=True)
class AcceptedStep:
    y: float
    h: float
    epoch: int
    output: bool


@dataclass
class IntegrationReplay:
    method: str
    radial_order: int
    angular_order: int
    seed: int
    maxy: float
    config: BKConfig
    r: torch.Tensor
    epochs: dict[int, FrozenEpoch] = field(default_factory=dict)
    steps: list[AcceptedStep] = field(default_factory=list)
    rejected: int = 0
    # Metadata only: actual host coupling at which the fresh grid was adapted.
    # Default preserves loading of historical replays made before this field.
    adaptation_c2: float | None = None

    def to(self,device):
        """Move a saved replay without touching a trainable initial condition."""
        memo={}
        def move(t):
            if id(t) not in memo:
                memo[id(t)]=t.to(device)
            return memo[id(t)]
        epochs={e:FrozenEpoch(e,move(g.points),move(g.edges),move(g.prepared))
                for e,g in self.epochs.items()}
        return replace(self,r=move(self.r),epochs=epochs)

    def metadata(self):
        return dict(method=self.method, seed=self.seed, maxy=self.maxy,
                    adaptation_c2=self.adaptation_c2,
                    radial_order=self.radial_order, angular_order=self.angular_order,
                    config={k: str(v) for k,v in asdict(self.config).items()},
                    steps=[asdict(s) for s in self.steps], rejected=self.rejected,
                    epochs={e:g.fingerprint() for e,g in self.epochs.items()},
                    differentiation='frozen importance grids, samples and accepted steps; first derivatives only')


@dataclass
class DifferentiableBKResult:
    r: torch.Tensor
    y: torch.Tensor
    N: torch.Tensor
    replay: IntegrationReplay
    evaluated_c2: float | None = None

    def __iter__(self):
        return iter((self.r, self.y, self.N))


def derivative_components(r, N, config, prepared, *, log_c2=None,
                          radial_order=8, angular_order=24, backend='cuda', _host_c2=None):
    """Return (K1, K2, Kf, total); retain the fixed lower-grid boundary."""
    _validate(r,N,config,log_c2)
    n, s = _evolution_interpolators(N,r,config)
    if backend == 'reference':
        from nlo_torch.bk.gradient_reference import k1_reference, k2_kf_reference
        one = k1_reference(r[1:],r,n,config,log_c2,radial_order,angular_order)
        total, two, fermion = k2_kf_reference(r[1:],prepared,s,config,log_c2)
    elif backend == 'cuda':
        if _host_c2 is None:
            _host_c2=config.C2 if log_c2 is None else math.exp(float(log_c2.detach()))
        one = autograd_kernels.k1(r[1:],r,n,config,log_c2,radial_order,angular_order,host_c2=_host_c2)
        total, two, fermion = autograd_kernels.k2_kf(r[1:],prepared,s,config,log_c2,host_c2=_host_c2)
    else:
        raise ValueError('backend must be cuda or reference')
    zero = N.new_zeros(1)
    one,two,fermion,total = (torch.cat((zero,x)) for x in (one,two,fermion,total))
    rhs = one+total
    if not bool(torch.isfinite(rhs).all()):
        raise FloatingPointError('nonfinite BK RHS: inspect interpolation and the frozen geometry')
    return one,two,fermion,rhs


def _validate(r,N,config,logc):
    if r.dtype is not torch.float64 or N.dtype is not torch.float64:
        raise TypeError('r, N0 and all gradients must be FP64')
    if r.device != N.device or r.ndim != 1 or N.shape != r.shape or r.numel()<3:
        raise ValueError('r and N must be matching vectors on the same device with >=3 nodes')
    if r.requires_grad:
        raise ValueError('the radial quadrature grid is fixed; differentiation is with respect to N0 and log(C2)')
    if not bool(torch.isfinite(r).all() & torch.isfinite(N).all()) or not bool((r>0).all() & (r.diff()>0).all()):
        raise ValueError('finite N and finite strictly increasing positive r are required')
    if (not supports_native_k1_config(config) or not config.CUDA_FUSION or not config.K1_FIXED
            or config.INTMETHOD_NLO is not IntegrationMethod.SHARED_SOBOL):
        raise NotImplementedError('this solver implements the production native64 + shared Sobol path')
    if logc is not None and (logc.ndim!=0 or logc.dtype is not torch.float64 or logc.device!=r.device or not bool(torch.isfinite(logc))):
        raise ValueError('log_c2 must be a finite FP64 scalar on the state device')


def rk2_step(N, h, rhs):
    """Explicit midpoint RK2, with gradients through both stages."""
    return N+h*rhs(N+.5*h*rhs(N))


def _two_halves(N,h,rhs):
    return rk2_step(rk2_step(N,h/2,rhs),h/2,rhs)


def _adaptive_trial(N,h,rhs):
    # Exactly the production five derivatives; reuse K1 for the first half-step.
    first=rhs(N)
    full=N+h*rhs(N+.5*h*first)
    half=N+.5*h*rhs(N+.25*h*first)
    second=rhs(half)
    doubled=half+.5*h*rhs(half+.25*h*second)
    return full,doubled


def _is_zero_adjoint(seed):
    """Exact zero only: nonfinite and subnormal cotangents must not be skipped.

    Kept separate so diagnostics can disable this optimization on the very same
    retained forward graph and measure the original complete reverse sweep.
    """
    return seed is None or not bool(torch.count_nonzero(seed))


class _RK2Checkpoint(torch.autograd.Function):
    """Exact discrete step adjoint, recomputing accepted stages only.

    The error-estimation-only RK branch is not retained or recomputed in reverse.
    Nonzero-adjoint stages are recomputed with saved, immutable geometry. Exact
    zero output cotangents return zeros without evaluating any RK stage.
    """
    @staticmethod
    def forward(ctx,N,logc,r,prepared,config,h,nr,na,method,host_c2,accepted):
        ctx.save_for_backward(N,logc,r,prepared)
        ctx.config,ctx.h,ctx.nr,ctx.na,ctx.method=config,h,nr,na,method
        ctx.host_c2=host_c2
        if accepted is not None:
            return accepted
        rhs=lambda n:derivative_components(r,n,config,prepared,log_c2=logc,
                                          radial_order=nr,angular_order=na,_host_c2=host_c2)[3]
        return rk2_step(N,h,rhs) if method=='fixed' else _two_halves(N,h,rhs)

    @staticmethod
    @once_differentiable
    def backward(ctx,seed):
        N,logc,r,prepared=ctx.saved_tensors
        # Autograd has already summed the future-state adjoint AND every direct
        # loss contribution at this output. Never infer support from rapidity,
        # loss values, or a tolerance: J^T @ 0 is exactly zero for this step.
        if _is_zero_adjoint(seed):
            state_grad = torch.zeros_like(N) if ctx.needs_input_grad[0] else None
            coupling_grad = torch.zeros_like(logc) if ctx.needs_input_grad[1] else None
            return (state_grad, coupling_grad) + (None,) * 9
        with torch.enable_grad():
            state=N.detach().requires_grad_(True)
            coupling=logc.detach().requires_grad_(ctx.needs_input_grad[1])
            rhs=lambda n:derivative_components(r,n,ctx.config,prepared,log_c2=coupling,
                                    radial_order=ctx.nr,angular_order=ctx.na,_host_c2=ctx.host_c2)[3]
            value=(rk2_step(state,ctx.h,rhs) if ctx.method=='fixed'
                   else _two_halves(state,ctx.h,rhs))
            variables=(state,coupling) if coupling.requires_grad else (state,)
            gradients=torch.autograd.grad(value,variables,seed,create_graph=False)
        return gradients[0],gradients[1] if coupling.requires_grad else None,None,None,None,None,None,None,None,None,None


def _stage_cache_step(N, logc, advance):
    """Build an isolated accepted-step graph without linking earlier stages."""
    with torch.enable_grad():
        state = N.detach().requires_grad_(True)
        coupling = logc.detach().requires_grad_(logc.requires_grad)
        value = advance(state, coupling)
    return state, coupling, value


def _stage_cache_trial(N, logc, h, rhs):
    """Same five derivatives/order as _adaptive_trial; only four retain a graph.

    The full-step error estimator uses the already computed first derivative,
    under no_grad. Its RHS graph is never retained. A rejected trial's returned
    cache is discarded by the controller before the next trial.
    """
    with torch.enable_grad():
        state = N.detach().requires_grad_(True)
        coupling = logc.detach().requires_grad_(logc.requires_grad)
        first = rhs(state, coupling)
        with torch.no_grad():
            full = state + h * rhs(state + .5 * h * first, coupling)
        half = state + .5 * h * rhs(state + .25 * h * first, coupling)
        second = rhs(half, coupling)
        value = half + .5 * h * rhs(half + .25 * h * second, coupling)
    return full, value, (state, coupling, value)


class _RK2StageCache(torch.autograd.Function):
    """Accepted local graph, original analytic CUDA VJPs, no RHS recomputation.

    Only save_for_backward owns the local graph, so the outer engine releases
    it even on a zero-adjoint step. Inner retain_graph=True permits repeated
    first-order VJPs when the caller retains the outer graph; it does not keep
    a graph alive after its outer saved tensors have been freed.
    """

    @staticmethod
    def forward(ctx, N, logc, cache):
        ctx.save_for_backward(*cache)
        # A distinct Tensor wrapper prevents overwriting the inner grad_fn.
        return cache[2].detach()

    @staticmethod
    @once_differentiable
    def backward(ctx, seed):
        state, coupling, value = ctx.saved_tensors
        if _is_zero_adjoint(seed):
            return (torch.zeros_like(state) if ctx.needs_input_grad[0] else None,
                    torch.zeros_like(coupling) if ctx.needs_input_grad[1] else None, None)
        variables = (state, coupling) if coupling.requires_grad else (state,)
        with torch.enable_grad():
            gradients = torch.autograd.grad(
                value, variables, seed, retain_graph=True, create_graph=False)
        return (gradients[0] if ctx.needs_input_grad[0] else None,
                gradients[1] if ctx.needs_input_grad[1] else None, None)


def _geometry(r,N,config,state,plan,y,host_c2):
    epoch = math.floor(y+1e-10)
    if epoch not in plan.epochs:
        with torch.no_grad():
            cfg = replace(config,C2=host_c2)
            _,s = _evolution_interpolators(N,r,cfg)
            state.set_epoch(y)
            state.ensure_grid(r[1:],r,s,cfg)
            plan.epochs[epoch] = FrozenEpoch(epoch,state.points,state.edges.detach().clone(),state.prepared)
    return epoch,plan.epochs[epoch].prepared


def solve_bk_differentiable(r, N0, config=BKConfig(), maxy=0.2, seed=0, *,
                            method='fixed', step_size=None, checkpoint_steps=True,
                            replay=None, log_c2=None, radial_order=8, angular_order=24,
                            progress_callback=None, backward_mode='checkpoint'):
    """Evolve a full-grid Tensor initial state without breaking its autograd graph.

    Returns FP64 r,y,N[y,r] plus an auditable IntegrationReplay. Pass replay to
    perturbations for finite differences. Save it with torch.save to preserve the
    exact Sobol points, importance edges, prepared geometry and accepted steps.
    Adaptive mode uses the original production RK2 step-doubling acceptance rule;
    accepted trajectories differentiate both half-steps. Checkpointing recomputes
    stages with nonzero cotangents, never truncates rapidity gradients, and never
    retrains a sampling grid. Strictly zero cotangents skip stage evaluation only.
    backward_mode='stage_cache' instead retains accepted local stage graphs and
    uses their analytic VJPs without RHS recomputation. Both modes skip exact-zero
    adjoints. The legacy checkpoint_steps=False raw-graph path is unchanged.
    """
    _validate(r,N0,config,log_c2)
    if not r.is_cuda:
        raise ValueError('the production differentiable solver requires CUDA; use the small reference RHS on CPU')
    if not math.isfinite(maxy) or maxy<0 or seed is None:
        raise ValueError('maxy must be finite/nonnegative and seed must be explicit')
    if config.EULER_METHOD:
        raise NotImplementedError('use fixed or adaptive RK2 in this interface')
    if method not in {'fixed','adaptive'}:
        raise ValueError('method must be fixed or adaptive')
    if backward_mode not in {'checkpoint', 'stage_cache'}:
        raise ValueError('backward_mode must be checkpoint or stage_cache')
    if backward_mode == 'stage_cache' and not checkpoint_steps:
        raise ValueError(
            'stage_cache requires the custom discrete adjoint (checkpoint_steps=True)')
    h = config.DE_SOLVER_STEP if step_size is None else float(step_size)
    if h<=0 or not math.isfinite(h):
        raise ValueError('step_size must be finite and positive')
    if method=='adaptive' and step_size is not None and step_size!=config.DE_SOLVER_STEP:
        raise ValueError('adaptive initial h must match production DE_SOLVER_STEP')
    logc = r.new_tensor(math.log(config.C2)) if log_c2 is None else log_c2
    # Keep fixed C2 bit-exact (no exp(log(C2)) round trip), and transfer a learned
    # scalar only once. Its analytic CUDA tangent still returns to the Tensor.
    host_c2=config.C2 if log_c2 is None else math.exp(float(logc.detach()))
    N = N0.clamp(0,1) if config.FORCE_POSITIVE_N else N0
    history,ys = [N],[0.]
    if replay is None:
        plan = IntegrationReplay(method,radial_order,angular_order,seed,maxy,config,r.detach().clone(),
                                 adaptation_c2=host_c2)
    else:
        plan = replay
        if plan.maxy!=maxy or plan.config!=config or not torch.equal(plan.r,r):
            raise ValueError('replay grid, config and maxy must match')
        method,radial_order,angular_order = plan.method,plan.radial_order,plan.angular_order
    state = SharedNLOState(seed=seed)

    def advance(value,coupling,h,prepared):
        rhs = lambda n: derivative_components(r,n,config,prepared,log_c2=coupling,
                    radial_order=radial_order,angular_order=angular_order,_host_c2=host_c2)[3]
        return rk2_step(value,h,rhs) if method=='fixed' else _two_halves(value,h,rhs)

    def apply_step(value,h,prepared):
        fn = lambda n,c: advance(n,c,h,prepared)
        if checkpoint_steps and torch.is_grad_enabled() and (value.requires_grad or logc.requires_grad):
            if backward_mode == 'stage_cache':
                cache = _stage_cache_step(value, logc, fn)
                return _RK2StageCache.apply(value, logc, cache)
            return _RK2Checkpoint.apply(value,logc,r,prepared,config,h,radial_order,angular_order,method,host_c2,None)
        return fn(value,logc)

    if replay is not None:
        for step in plan.steps:
            N = apply_step(N,step.h,plan.epochs[step.epoch].prepared)
            if step.output:
                N = N.clamp(0,1) if config.FORCE_POSITIVE_N else N
                history.append(N)
                ys.append(step.y+step.h)
    else:
        y,next_output = 0.,min(config.DE_SOLVER_STEP,maxy)
        while y < maxy-1e-12*max(1.,maxy):
            epoch,prepared = _geometry(r,N,config,state,plan,y,host_c2)
            boundary = math.floor(y+1e-10)+1
            if abs(boundary-next_output)<=8*torch.finfo(r.dtype).eps*max(1.,abs(next_output)):
                boundary=next_output
            step = min(h,next_output-y,boundary-y)
            if step<=torch.finfo(r.dtype).eps*max(1.,abs(y)):
                raise RuntimeError(f'BK RK2 step underflow at y={y}')
            if method=='adaptive':
                def trial(value,coupling,step=step,prepared=prepared):
                    rhs = lambda n: derivative_components(r,n,config,prepared,log_c2=coupling,
                                radial_order=radial_order,angular_order=angular_order,_host_c2=host_c2)[3]
                    return _adaptive_trial(value,step,rhs)
                use_adjoint=checkpoint_steps and torch.is_grad_enabled() and (N.requires_grad or logc.requires_grad)
                use_cache = use_adjoint and backward_mode == 'stage_cache'
                if use_cache:
                    def cached_rhs(value, coupling):
                        return derivative_components(
                            r, value, config, prepared, log_c2=coupling,
                            radial_order=radial_order, angular_order=angular_order,
                            _host_c2=host_c2)[3]
                    full, half, cache = _stage_cache_trial(N, logc, step, cached_rhs)
                elif use_adjoint:
                    with torch.no_grad():
                        full,half=trial(N,logc)
                else:
                    full,half=trial(N,logc)
                with torch.no_grad():
                    error = (half-full).abs()/3
                    tolerance = config.DE_SOLVER_ABSERR+config.DE_SOLVER_RELERR*half.abs()
                    ratio = float((error/tolerance).max())
                if not math.isfinite(ratio):
                    if use_cache:
                        del cache, full, half
                    raise FloatingPointError(f'nonfinite RK2 error at y={y}')
                if ratio>1:
                    plan.rejected+=1
                    h=step*max(.1,.9*ratio**(-1/3))
                    if use_cache:
                        del cache, full, half
                    continue
                h=step*(5. if ratio==0 else min(5.,.9*ratio**(-1/3)))
                if use_cache:
                    N = _RK2StageCache.apply(N, logc, cache)
                    del cache, full, half
                else:
                    N=(_RK2Checkpoint.apply(N,logc,r,prepared,config,step,radial_order,angular_order,method,host_c2,half)
                       if use_adjoint else half)
            else:
                N=apply_step(N,step,prepared)
            oldy,y=y,y+step
            output = y>=next_output-1e-12*max(1.,maxy)
            plan.steps.append(AcceptedStep(oldy,step,epoch,output))
            if progress_callback is not None:
                progress_callback(plan.steps[-1])
            if output:
                N=N.clamp(0,1) if config.FORCE_POSITIVE_N else N
                if not bool(torch.isfinite(N).all()):
                    raise FloatingPointError(f'nonfinite BK amplitude at y={y}')
                history.append(N)
                ys.append(y)
                next_output=min(next_output+config.DE_SOLVER_STEP,maxy)
    return DifferentiableBKResult(r,r.new_tensor(ys),torch.stack(history),plan,host_c2)


__all__ = ['solve_bk_differentiable','derivative_components','rk2_step',
           'IntegrationReplay','DifferentiableBKResult']
