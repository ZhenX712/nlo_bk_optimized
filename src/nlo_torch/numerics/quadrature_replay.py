"""Record and replay the actual production FP64 GL/Vegas quadrature.

Only geometry, density and baseline estimator-combination weights are frozen.
The integrand is reevaluated on the connected amplitude Tensor during replay.
"""
from contextvars import ContextVar
from dataclasses import dataclass,field,replace
from contextlib import contextmanager

import torch


ACTIVE_QUADRATURE = ContextVar('nlo_fp64_quadrature',default=None)


@dataclass
class FrozenIteration:
    samples: int
    edges: torch.Tensor | None = None
    batches: list[tuple[torch.Tensor,torch.Tensor]] = field(default_factory=list)

    def add(self,points,weights):
        self.batches.append((points.detach().clone(),weights.detach().clone()))

    def to(self,device):
        return FrozenIteration(self.samples,None if self.edges is None else self.edges.to(device),
                               [(x.to(device),w.to(device)) for x,w in self.batches])

    def evaluate(self,function):
        total=self.batches[0][0].new_zeros(())
        for points,weights in self.batches:
            value=function(points)
            if value.shape!=weights.shape or value.dtype is not torch.float64:
                raise ValueError('replayed integrands must return one FP64 value per point')
            total=total+(value*weights).sum()
        return total/self.samples


@dataclass
class FrozenIntegral:
    kind: str
    bounds: torch.Tensor
    iterations: list[FrozenIteration] = field(default_factory=list)
    combination_weights: torch.Tensor | None = None
    error: torch.Tensor | None = None
    n_eval: int = 0
    converged: bool = False
    seed: int | None = None

    def to(self,device):
        return replace(self,bounds=self.bounds.to(device),iterations=[i.to(device) for i in self.iterations],
                combination_weights=None if self.combination_weights is None else self.combination_weights.to(device),
                error=None if self.error is None else self.error.to(device))

    def finish(self,error,n_eval,converged,seed):
        self.error=error.detach().clone()
        self.n_eval,self.converged,self.seed=n_eval,converged,seed

    def evaluate(self,function):
        from nlo_torch.numerics.integration import IntegralResult
        values=torch.stack([i.evaluate(function) for i in self.iterations])
        if self.kind=='gauss':
            value=values[0]
        else:
            value=(self.combination_weights*values).sum()/self.combination_weights.sum()
        if not bool(torch.isfinite(value)):
            raise FloatingPointError('nonfinite replayed integral; inspect the unchanged impact factor and sampling')
        return IntegralResult(value,self.error,self.n_eval,self.converged,self.seed)


@dataclass
class QuadratureTape:
    calls: list[FrozenIntegral] = field(default_factory=list)
    replay: bool = False
    cursor: int = 0

    def to(self,device):
        return QuadratureTape(calls=[c.to(device) for c in self.calls])

    def begin(self,kind,bounds):
        if bounds.dtype is not torch.float64:
            raise TypeError('quadrature recording supports FP64 only')
        if self.replay:
            if self.cursor>=len(self.calls):
                raise ValueError('the DIS request made more integrals than its replay')
            call=self.calls[self.cursor]
            self.cursor+=1
            if call.kind!=kind or not torch.equal(call.bounds,bounds):
                raise ValueError('quadrature replay kind/domain differs')
            return call
        call=FrozenIntegral(kind,bounds.detach().clone())
        self.calls.append(call)
        return call

    @contextmanager
    def activate(self,*,replay=False):
        self.replay,self.cursor=replay,0
        token=ACTIVE_QUADRATURE.set(self)
        try:
            yield self
            if replay and self.cursor!=len(self.calls):
                raise ValueError('the DIS request made fewer integrals than its replay')
        finally:
            ACTIVE_QUADRATURE.reset(token)

