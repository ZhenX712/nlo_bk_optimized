"""Initial-amplitude gradients of production FP64 LO and massive NLO DIS.

No impact factor, phase-space map, coupling, tripole, or UV subtraction is changed.
Quadrature adaptation, inverse-variance combination weights and interpolation
cutoff searches are recorded once and treated as fixed numerical decisions.
"""
from dataclasses import dataclass,field,replace

import torch

from nlo_torch.dipole.amplitude import BKDipole
from nlo_torch.dipole.table import DipoleTable
from nlo_torch.dis.config import DISConfig
from nlo_torch.dis import observables
from nlo_torch.numerics.quadrature_replay import QuadratureTape


class _RecordedBKDipole(BKDipole):
    def __init__(self,table,radii,replay):
        super().__init__(table)
        self._radii,self._replay=radii,replay

    def _find_maxr_interpolate(self,Y):
        if self._replay:
            if Y not in self._radii:
                raise ValueError('DIS interpolation rapidity differs from its replay')
            self._maxr_interpolate=self._radii[Y]
        else:
            super()._find_maxr_interpolate(Y)
            self._radii[Y]=self._maxr_interpolate


@dataclass
class DISReplay:
    r: torch.Tensor
    y: torch.Tensor
    Q2: torch.Tensor
    xbj: torch.Tensor
    x0: float
    config: DISConfig
    observable: str
    quadrature_points: int
    batch_size: int
    seed: int
    tape: QuadratureTape=field(default_factory=QuadratureTape)
    saturation_radii: dict[float,float]=field(default_factory=dict)
    baseline: torch.Tensor | None=None

    def to(self,device):
        return replace(self,r=self.r.to(device),y=self.y.to(device),Q2=self.Q2.to(device),
                xbj=self.xbj.to(device),tape=self.tape.to(device),
                baseline=None if self.baseline is None else self.baseline.to(device),
                saturation_radii=dict(self.saturation_radii))


def _table(result,x0):
    if isinstance(result,DipoleTable):
        return result
    return DipoleTable(result.r,result.y,result.N,x0)


def _validate(table,Q2,xbj):
    if (table.N.dtype is not torch.float64 or Q2.dtype is not torch.float64
            or xbj.dtype is not torch.float64 or table.N.device!=Q2.device or Q2.device!=xbj.device):
        raise TypeError('DIS table and kinematics must be FP64 on one device')
    if Q2.requires_grad or xbj.requires_grad or table.r.requires_grad or table.y.requires_grad:
        raise ValueError('this interface differentiates table amplitudes; DIS geometry/kinematics are fixed')
    observables._validate_kinematics(Q2,xbj)


@torch.no_grad()
def make_dis_replay(result,Q2,xbj,config=DISConfig(),*,x0=.01,observable='F2',
                    quadrature_points=24,batch_size=65536,seed=22):
    table=_table(result,x0)
    _validate(table,Q2,xbj)
    if observable not in {'F2','FL','FT'}:
        raise ValueError('observable must be F2, FL or FT')
    # FP64 already selects the original PyTorch impact factors. Explicit flags
    # also prevent future dispatch changes from entering a float32 custom kernel.
    config=replace(config,cuda_fusion=False,cuda_nested=False,cuda_accurate=False)
    plan=DISReplay(table.r.detach().clone(),table.y.detach().clone(),Q2.detach().clone(),
                    xbj.detach().clone(),table.x0,config,observable,quadrature_points,batch_size,seed)
    dipole=_RecordedBKDipole(table,plan.saturation_radii,False)
    with plan.tape.activate():
        baseline=getattr(observables,observable)(Q2,xbj,dipole,config,
                    quadrature_points=quadrature_points,batch_size=batch_size,seed=seed)
    if not bool(torch.isfinite(baseline.value)):
        raise FloatingPointError('the production FP64 DIS baseline is nonfinite')
    plan.baseline=baseline.value.detach().clone()
    return plan


def structure_function_differentiable(result,Q2,xbj,config=None,*,x0=.01,
                                      observable=None,replay=None,**integration_options):
    table=_table(result,x0)
    _validate(table,Q2,xbj)
    selected=observable or (replay.observable if replay is not None else 'F2')
    plan=(make_dis_replay(table,Q2,xbj,config or DISConfig(),observable=selected,**integration_options)
          if replay is None else replay)
    if (not torch.equal(plan.r,table.r) or not torch.equal(plan.y,table.y)
            or not torch.equal(plan.Q2,Q2) or not torch.equal(plan.xbj,xbj) or plan.x0!=table.x0):
        raise ValueError('DIS replay must match the table geometry and kinematics')
    if selected!=plan.observable:
        raise ValueError('DIS replay observable differs')
    if config is not None and replace(config,cuda_fusion=False,cuda_nested=False,cuda_accurate=False)!=plan.config:
        raise ValueError('DIS replay physics configuration differs')
    dipole=_RecordedBKDipole(table,plan.saturation_radii,True)
    execution=QuadratureTape(calls=plan.tape.calls)
    with execution.activate(replay=True):
        result=getattr(observables,plan.observable)(Q2,xbj,dipole,plan.config,
                    quadrature_points=plan.quadrature_points,batch_size=plan.batch_size,seed=plan.seed)
    return result,plan


__all__=['DISReplay','make_dis_replay','structure_function_differentiable']
