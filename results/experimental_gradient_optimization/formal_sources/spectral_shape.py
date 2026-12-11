"""Fixed-coverage no-flat and adjacent-log-slope smoothing for Y=0 and Y=2."""
import math
import numpy as np
import torch
from .quadrature import gauss_spectra


def enabled(config, phase):
    return phase >= 3 and config.get('spectral_shape', {}).get('enabled', False)


class SpectralShape:
    def __init__(self, config):
        self.options = config['spectral_shape']
        self.reference = None
        self.weights = {}
        self.reference_iteration = 0
        self.weight_block = 0

    def domain(self, k, y):
        if y == 0:
            return torch.ones_like(k, dtype=torch.bool)
        lo, hi = self.options['windows'][str(y)]
        return (k > lo) & (k < hi)

    def nodes(self, k, y, stride):
        ids = torch.nonzero(self.domain(k, y)).flatten()
        if len(ids) < 3:
            raise ValueError('Too few k nodes for spectral shape constraints')
        return torch.unique(torch.cat((ids[::stride], ids[-1:])), sorted=True)

    def state_dict(self):
        return {'options': self.options, 'reference': self._cpu_reference(self.reference),
                'weights': dict(self.weights), 'reference_iteration': self.reference_iteration,
                'weight_block': self.weight_block}

    @staticmethod
    def _cpu_reference(reference):
        if reference is None:
            return None
        return {key:{name:(value.detach().cpu().clone() if isinstance(value,torch.Tensor) else value)
                     for name,value in ref.items()} for key,ref in reference.items()}

    def load_state_dict(self, state):
        if state is None:
            return
        if state['options'] != self.options:
            raise ValueError('Spectral-shape configuration changed on resume')
        self.reference = self._cpu_reference(state['reference'])
        self.weights = dict(state['weights'])
        self.reference_iteration = state['reference_iteration']
        self.weight_block = state['weight_block']

    @torch.no_grad()
    def prepare(self, problem, iteration):
        if self.reference is not None:
            return False
        s, k = problem.spectra(), problem.operator().k
        positive_ys = self.options.get('reference_requires_positive_rapidities',self.options['rapidities'])
        if not all(bool((s[problem.ys.index(y), self.domain(k, y)] > 0).all()) for y in positive_ys):
            return False
        logs = problem.log_profiles().cpu().numpy()
        zero24 = gauss_spectra(problem.r.cpu().numpy(), logs, np.array([0.]),
                               taper=problem.config['fourier']['taper'], order=24)[:, 0]
        zero40 = gauss_spectra(problem.r.cpu().numpy(), logs, np.array([0.]),
                               taper=problem.config['fourier']['taper'], order=40)[:, 0]
        if not np.allclose(zero24, zero40, rtol=1e-9, atol=1e-9):
            raise ValueError('The k=0 reference failed its independent quadrature audit')
        self.reference = {}
        for y in self.options['rapidities']:
            ids = self.nodes(k, y, self.options['coarse_stride'])
            values = s[problem.ys.index(y), ids]
            zero = float(zero40[problem.ys.index(y)])
            active = (torch.minimum(values[:-1], values[1:]) > self.options['active_floor']) & (
                torch.maximum(values[:-1], values[1:]) < zero/2)
            smooth = torch.minimum(values[:-1], values[1:]) > self.options['smooth_active_floor']
            edge = float(k[ids[1:][smooth]].max()) if bool(smooth.any()) else float(k[ids[0]])
            self.reference[str(y)] = {'nodes': ids.cpu(), 'active': active.cpu(), 'smooth': smooth.cpu(),
                'smooth_edge': edge, 'S_k_zero': zero,
                'S_k_zero_Gauss24_vs40': float(abs(zero24[problem.ys.index(y)]-zero)),
                'k': k.cpu().clone()}
        self.reference_iteration = iteration
        self.weight_block = iteration
        raw = self.raw_smoothing(s, k, problem.ys)
        chi = float(problem.data()[1])
        fraction = self.options['initial_smoothing_data_fraction']/len(self.options['rapidities'])
        fractions = self.options.get('initial_smoothing_data_fraction_by_Y',{})
        cap = self.options['smoothing_weight_cap']
        self.weights = {key: min(cap, fractions.get(key,fraction)*chi/max(float(value), 1e-30)) for key,value in raw.items()}
        for key in self.reference:
            self.reference[key]['initial_smoothing_weight'] = self.weights[key]
        return True

    def before_block(self, iteration):
        if self.reference is None or iteration <= self.weight_block:
            return False
        exponent = max(0, iteration-self.reference_iteration-1)
        changed = False
        for key, ref in self.reference.items():
            initial = ref['initial_smoothing_weight']
            cap = self.options['smoothing_weight_cap']
            value = min(cap, initial*self.options['smoothing_weight_growth']**min(exponent, 40))
            changed = changed or value != self.weights[key]
            self.weights[key] = value
        self.weight_block = iteration
        return changed

    def _reference(self, k, y):
        ref = self.reference[str(y)]
        if not torch.equal(ref['k'].to(k), k):
            raise ValueError('Shape masks belong to a different momentum grid')
        return ref

    def flat_residuals(self, s, k, ys):
        result = {}
        for y in self.options['rapidities']:
            ids = self.nodes(k, y, self.options['coarse_stride'])
            if self.reference is None:
                value = s.new_full((len(ids)-1,), -1.)
            else:
                ref = self._reference(k, y)
                ids = ref['nodes'].to(k.device)
                slope = s[ys.index(y), ids].clamp_min(self.options['log_floor']).log().diff()/k[ids].log().diff()
                value = torch.where(ref['active'].to(k.device), slope+self.options['slope_epsilon'], slope*0-1)
            result[f'no_flat_Y{y}'] = value
        return result

    def raw_smoothing(self, s, k, ys):
        result = {}
        for y in self.options['rapidities']:
            ref = self._reference(k, y)
            ids = ref['nodes'].to(k.device)
            dx = k[ids].log().diff()
            slope = s[ys.index(y), ids].clamp_min(self.options['log_floor']).log().diff()/dx
            smooth = ref['smooth'].to(k.device)
            delta = torch.where(smooth[:-1] & smooth[1:], slope.diff(), slope.diff()*0)
            value = (delta.square()/((dx[:-1]+dx[1:])/2)).sum()
            tail_ids = self.nodes(k, y, self.options['tail_stride'])
            tail_dx = k[tail_ids].log().diff()
            tail_slope = s[ys.index(y), tail_ids].clamp_min(self.options['log_floor']).log().diff()/tail_dx
            tail_delta = torch.where(k[tail_ids[1:-1]] >= ref['smooth_edge'], tail_slope.diff(), tail_slope.diff()*0)
            value = value+(tail_delta.square()/((tail_dx[:-1]+tail_dx[1:])/2)).sum()
            result[str(y)] = value
        return result

    def components(self, s, k, ys, zero):
        if self.reference is None:
            return {'loss':zero, 'roughness':zero, 'weight':0., 'passed':False, 'active':False}
        raw = self.raw_smoothing(s, k, ys)
        positive = all(bool((s[ys.index(y), self.domain(k,y)] > 0).all()) for y in self.options['rapidities'])
        return {'loss':sum(self.weights[key]*value for key,value in raw.items()),
                'roughness':sum(raw.values()), 'weight':sum(self.weights.values()),
                'passed':positive, 'active':True}

    @torch.no_grad()
    def report(self, s, k, ys):
        result = {'enforced':True, 'reference_prepared':self.reference is not None, 'passed':False,
                  'smoothing_definition':'sum of squared changes of adjacent log-slopes divided by midpoint log-k spacing',
                  'smoothing_is_soft':True, 'by_Y':{}}
        flat = self.flat_residuals(s,k,ys)
        raw = self.raw_smoothing(s,k,ys) if self.reference is not None else {}
        for y in self.options['rapidities']:
            ref = self.reference[str(y)] if self.reference is not None else None
            mask = self.domain(k,y)
            value = flat[f'no_flat_Y{y}']
            result['by_Y'][str(y)] = {'k_min':float(k[mask].min()), 'k_max':float(k[mask].max()),
                'active_no_flat_segments':int(ref['active'].sum()) if ref else 0,
                'no_flat_violating_segments':int((value > 0).sum()),
                'maximum_no_flat_residual':float(value.max()),
                'S_k_zero_reference':ref['S_k_zero'] if ref else None,
                'smoothing_T':float(raw[str(y)]) if ref else None,
                'smoothing_weight':self.weights.get(str(y),0.),
                'smoothing_loss':float(raw[str(y)])*self.weights[str(y)] if ref else 0.,
                'positive_domain':bool((s[ys.index(y),mask] > 0).all())}
        result['passed'] = self.reference is not None and all(
            v['no_flat_violating_segments']==0 and v['positive_domain'] for v in result['by_Y'].values())
        return result
