"""Differentiable amplitudes with exactly the production Filon discretization.

SciPy constructs geometry-only linear spline maps and oscillatory moments. No
amplitude, trainable coefficient or loss is converted to NumPy or reconstructed.
The radial grid and requested momenta are fixed, nondifferentiable quadrature.
"""
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss,legvander
from scipy.interpolate import CubicSpline,make_interp_spline
from scipy.special import j0,hankel1e,spherical_jn
import torch


@dataclass
class FilonPlan:
    r: torch.Tensor
    k: torch.Tensor
    logn_map: torch.Tensor
    endpoint_slope: torch.Tensor
    moments: torch.Tensor
    zero_nodes: torch.Tensor
    outside_nodes: torch.Tensor
    rmax: float
    panels: int
    moment_order: int
    spline_degree: int

    def to(self,device):
        return FilonPlan(*(x.to(device) for x in (self.r,self.k,self.logn_map,self.endpoint_slope,
                        self.moments,self.zero_nodes,self.outside_nodes)),
                        self.rmax,self.panels,self.moment_order,self.spline_degree)


def make_filon_plan(r,k,*,rmax=None,panels=8192,moment_order=24,spline_degree=5):
    if r.requires_grad or k.requires_grad:
        raise ValueError('Filon geometry is fixed; differentiation is with respect to amplitudes')
    if r.dtype is not torch.float64 or k.dtype is not torch.float64 or r.device!=k.device:
        raise ValueError('r and k must be FP64 tensors on one device')
    rr,kk=r.detach().cpu().numpy(),k.detach().cpu().numpy()
    if (rr.ndim!=1 or len(rr)<3 or kk.ndim!=1 or not np.isfinite(rr).all()
            or not np.isfinite(kk).all() or np.any(kk<=0) or np.any(np.diff(rr)<=0) or rr[0]<=0):
        raise ValueError('finite ordered positive radii and positive momenta are required')
    if spline_degree not in (3,5,7) or (spline_degree>3 and len(rr)<=spline_degree):
        raise ValueError('the production spline degrees are 3, 5 and 7 with sufficient knots')
    rmax=float(rr[-1] if rmax is None else rmax)
    if rmax<=rr[0] or not np.isfinite(rmax) or panels<16 or moment_order<12:
        raise ValueError('invalid Fourier domain or quadrature resolution')
    edges=np.unique(np.r_[0,np.geomspace(rr[0]*1e-3,rmax,panels+1),rr[(rr>0)&(rr<rmax)],rmax])
    left,right=edges[:-1],edges[1:]
    centre,half=(left+right)/2,(right-left)/2
    lobatto=np.array([-1.,-np.sqrt(3/7),0.,np.sqrt(3/7),1.])
    nodes=centre[:,None]+half[:,None]*lobatto
    nodes[:,0],nodes[:,-1]=left,right
    logr=np.log(rr)
    identity=np.eye(len(rr),dtype=np.float64)
    spline=(CubicSpline(logr,identity,axis=0,bc_type='natural') if spline_degree==3
            else make_interp_spline(logr,identity,k=spline_degree,axis=0))
    logs=np.log(np.maximum(nodes,np.finfo(float).tiny))
    matrix=spline(np.clip(logs,logr[0],logr[-1]))
    slope=spline(logr[0],1)
    below=logs<logr[0]
    endpoint=np.zeros(len(rr));endpoint[0]=1
    matrix[below]=endpoint+(logs[below]-logr[0])[:,None]*slope
    t,weights=leggauss(moment_order)
    basis=np.ones((moment_order,5))
    for i in range(5):
        for j in range(5):
            if i!=j:
                basis[:,i]*=(t-lobatto[j])/(lobatto[i]-lobatto[j])
    radii=centre[:,None]+half[:,None]*t
    projection=legvander(t,moment_order-1).T*weights[None,:]
    projection*=(2*np.arange(moment_order)+1)[:,None]/2
    moments=[]
    for momentum in kk:
        frequency=momentum*half
        low=frequency<=4
        values=np.empty((len(half),5))
        values[low]=half[low,None]*np.einsum('pq,qi->pi',radii[low]*j0(momentum*radii[low])*weights,basis)
        if np.any(~low):
            order=np.arange(moment_order)
            fourier=2*(1j**order[:,None])*spherical_jn(order[:,None],frequency[None,~low])
            oscillatory=fourier.T@projection
            envelope=radii[~low]*hankel1e(0,momentum*radii[~low])
            values[~low]=half[~low,None]*np.real(np.exp(1j*momentum*centre[~low,None])*((oscillatory*envelope)@basis))
        moments.append(values.reshape(-1))
    convert=lambda x:torch.as_tensor(np.ascontiguousarray(x),device=r.device,dtype=torch.float64)
    return FilonPlan(r.detach().clone(),k.detach().clone(),convert(matrix.reshape(-1,len(rr))),
                     convert(slope),convert(np.stack(moments)),
                     torch.as_tensor((nodes==0).reshape(-1),device=r.device),
                     torch.as_tensor((nodes>rr[-1]).reshape(-1),device=r.device),
                     rmax,panels,moment_order,spline_degree)


def fourier_bessel_differentiable(r,amplitude,k,*,plan=None,**options):
    if amplitude.dtype is not torch.float64 or amplitude.device!=r.device:
        raise ValueError('amplitudes must be FP64 on the grid device')
    if amplitude.ndim not in (1,2) or amplitude.shape[-1]!=r.numel():
        raise ValueError('amplitudes must have shape [Nr] or [Ny,Nr]')
    if not bool(torch.isfinite(amplitude).all()) or not bool(((amplitude>=0)&(amplitude<=1)).all()):
        raise ValueError('the production Filon definition requires amplitudes in [0,1]')
    plan=make_filon_plan(r,k,**options) if plan is None else plan
    if options and plan is not None:
        for name,value in options.items():
            if value is not None and getattr(plan,name)!=value:
                raise ValueError('Filon plan options differ from this request')
    if not torch.equal(plan.r,r) or not torch.equal(plan.k,k):
        raise ValueError('Filon plan must match the exact grid and momenta')
    scalar=amplitude.ndim==1
    values=amplitude.unsqueeze(0) if scalar else amplitude
    logn=values.clamp_min(1e-300).log()
    slope=logn@plan.endpoint_slope
    if bool(((values[:,0]>0)&(slope<=0)).any()):
        raise ValueError('small-r continuation requires a positive dipole slope')
    node_logn=logn@plan.logn_map.T
    s=-torch.expm1(node_logn.clamp_max(0))
    s=torch.where(plan.zero_nodes,1.,torch.where(plan.outside_nodes,0.,s))
    result=2*torch.pi*(s@plan.moments.T)
    return result[0] if scalar else result


__all__=['FilonPlan','make_filon_plan','fourier_bessel_differentiable']
