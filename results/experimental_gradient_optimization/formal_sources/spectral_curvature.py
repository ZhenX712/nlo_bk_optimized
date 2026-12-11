"""Protected one-sign log-spectrum curvature on a fixed log-momentum grid."""
import torch


def enabled(config, phase):
    options = config.get('constraints', {}).get('log_curvature', {})
    return phase >= 3 and options.get('enabled', False)


def sample(k, spectrum, options):
    """Use log-linear interpolation and centered second differences.

    The linear continuation below log_floor only keeps restoration/guard
    evaluations defined. Positivity remains a separate protected condition;
    reports cannot pass a spectrum containing nonpositive source values.
    """
    bounds = k.new_tensor(options['k_window']).log()
    x = k.log()
    grid = torch.linspace(bounds[0], bounds[1], options['points'], device=k.device, dtype=k.dtype)
    upper = torch.searchsorted(x, grid).clamp(1, len(x)-1)
    lower = upper-1
    fraction = (grid-x[lower])/(x[upper]-x[lower])
    floor = options['log_floor']
    z = spectrum.clamp_min(floor).log()+(spectrum/floor-1).clamp_max(0)
    sampled = z[lower]+fraction*(z[upper]-z[lower])
    slope = sampled.diff()/(grid[1]-grid[0])
    curvature = slope.diff()/(grid[1]-grid[0])
    source = spectrum[lower.min():upper.max()+1]
    positive = bool(torch.isfinite(source).all() and (source > 0).all())
    return grid, sampled, slope, curvature, positive


def residuals(spectra, k, ys, config, phase):
    if not enabled(config, phase):
        return {}
    options = config['constraints']['log_curvature']
    sign = 1 if options['sign'] == 'nonpositive' else -1
    return {f"log_curvature_{options['sign']}_Y{y}":
            sign*sample(k, spectra[ys.index(y)], options)[3]+options['margin']
            for y in options['rapidities']}


@torch.no_grad()
def report(spectra, k, ys, config, phase):
    result = {'enforced': enabled(config, phase), 'passed': None, 'by_Y': {}}
    if not result['enforced']:
        return result
    options = config['constraints']['log_curvature']
    sign = 1 if options['sign'] == 'nonpositive' else -1
    result.update(sign=options['sign'], closed_k_window=options['k_window'],
                  points=options['points'], margin=options['margin'],
                  definition='Centered d2 ln S / d(ln k)2 after log-linear interpolation',
                  scope='Fixed uniform log-k grid; no continuum guarantee')
    for y in options['rapidities']:
        grid, _, slope, curvature, positive = sample(k, spectra[ys.index(y)], options)
        residual = sign*curvature+options['margin']
        finite = bool(torch.isfinite(curvature).all())
        result['by_Y'][str(y)] = {
            'positive_source_spectrum': positive, 'finite': finite,
            'checked_curvatures': curvature.numel(),
            'positive_curvatures': int((curvature > 0).sum()),
            'negative_curvatures': int((curvature < 0).sum()),
            'violating_curvatures': int((residual > 0).sum()),
            'minimum_curvature': float(curvature.min()), 'maximum_curvature': float(curvature.max()),
            'maximum_residual': float(residual.max()),
            'worst_k': float(grid[1:-1][residual.argmax()].exp()),
            'minimum_log_slope': float(slope.min()), 'maximum_log_slope': float(slope.max()),
            'passed': positive and finite and bool((residual <= 0).all())}
    result['passed'] = all(row['passed'] for row in result['by_Y'].values())
    return result
