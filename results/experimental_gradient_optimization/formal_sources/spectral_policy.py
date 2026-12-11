"""Worst-violation restoration, followed by spectrum-feasible data fitting."""
import torch


def settings(config):
    return config.get('spectral_optimization', {})


def enabled(config, phase):
    return phase >= 3 and settings(config).get('enabled', False)


def monotonicity_residuals(spectra, k, constraints):
    """Grid slopes, with a positive normalized decrease required in strict mode."""
    scale = (.01/(1+(k/2).square()).square()).clamp_min(1e-9)
    slope_scale = ((scale[:-1]+scale[1:])*.5).clamp_min(1e-8)
    slopes = spectra[:2].diff(dim=-1)/(k.log().diff()*slope_scale)
    strict = constraints.get('monotonicity_mode', 'nonincrease') == 'strict_decrease'
    margin = constraints['monotonicity_margin'] if strict else 0.
    prefix = 'strict_decrease' if strict else 'nonincrease'
    return {f'{prefix}_Y{y}': (slopes[index]+margin)[monotonicity_mask(k, constraints, y)] for index, y in enumerate((0, 2))
            if y in constraints.get('monotonicity_y', [0, 2])}


def monotonicity_mask(k, constraints, y):
    window = constraints.get('monotonicity_window_by_Y', {}).get(str(y))
    if window is None:
        return torch.ones(len(k)-1, device=k.device, dtype=torch.bool)
    if constraints.get('monotonicity_window_closed', False):
        active = (k >= window[0]) & (k <= window[1])
    else:
        active = (k > window[0]) & (k < window[1])
    return active[:-1] & active[1:]


def monotonicity_report(spectra, k, constraints, *, enforced):
    mode = constraints.get('monotonicity_mode', 'nonincrease')
    result = {'enforced': enforced, 'mode': mode,
              'minimum_normalized_decrease': constraints.get('monotonicity_margin', 0.) if mode == 'strict_decrease' else 0.,
              'constrained_Y': constraints.get('monotonicity_y', [0, 2]) if enforced else [],
              'scope': 'Adjacent nodes on the checked momentum grid; no continuum guarantee',
              'passed': None, 'by_Y': {}}
    if enforced:
        residuals = monotonicity_residuals(spectra, k, constraints)
        for name, residual in residuals.items():
            y = int(name.rsplit('Y', 1)[1])
            difference = spectra[(0, 2).index(y)].diff()[monotonicity_mask(k, constraints, y)]
            result['by_Y'][str(y)] = {
                'checked_intervals': difference.numel(), 'increasing_intervals': int((difference > 0).sum()),
                'open_k_window': (None if constraints.get('monotonicity_window_closed', False) else
                                  constraints.get('monotonicity_window_by_Y', {}).get(str(y))),
                'closed_k_window': (constraints.get('monotonicity_window_by_Y', {}).get(str(y))
                                    if constraints.get('monotonicity_window_closed', False) else None),
                'flat_intervals': int((difference == 0).sum()), 'maximum_adjacent_difference': float(difference.max()),
                'maximum_normalized_residual': float(residual.max()), 'passed': bool((residual <= 0).all())}
        result['passed'] = all(value['passed'] for value in result['by_Y'].values())
    return result


def focused_penalty(residuals, topk=32, margin=0.):
    """Each family contributes its maximum and top-k positive square means."""
    terms = []
    for value in residuals.values():
        positive = (value.reshape(-1)+margin).relu()
        worst = positive.topk(min(topk, positive.numel())).values
        terms.append(positive.max().square()+worst.square().mean())
    if not terms:
        raise ValueError('Restoration requires at least one protected condition')
    return torch.stack(terms).sum()


def feasibility_metrics(residuals, topk=32, margin=1e-4):
    maxima = {name: float(value.detach().max()) for name, value in residuals.items()}
    maximum = max(maxima.values())
    return {'feasible': maximum <= 0., 'interior_feasible': maximum <= -margin,
            'maximum_scaled_violation': max(maximum, 0.), 'maximum_residual': maximum,
            'by_condition': maxima,
            'focused_loss': float(focused_penalty(residuals, topk).detach())}


def loss_components(config, phase, values, inequality, mode='legacy', protected=None):
    zero = values['chi2'].new_zeros(())
    smoothing = values.get('spectral_smoothing', {}).get('loss', zero)
    if enabled(config, phase) and mode == 'restoration':
        policy = settings(config)
        restoration = focused_penalty(protected, policy['topk'], policy['interior_margin'])
        restoration = policy.get('restoration_weight', 1.)*restoration
        data_weight = policy.get('restoration_data_weight', 0.)
        physics_weight = policy.get('restoration_physics_weight', 0.)
        return {'total': restoration+data_weight*values['chi2']+physics_weight*values['physics']['loss']+smoothing,
                'inequality': zero, 'restoration': restoration,
                'data_weight': data_weight, 'physics_weight': physics_weight}
    al = sum(inequality.loss(values['residuals']).values()) if inequality is not None else zero
    return {'total': values['chi2']+values['physics']['loss']+al+smoothing,
            'inequality': al, 'restoration': zero, 'data_weight': 1., 'physics_weight': 1.}
