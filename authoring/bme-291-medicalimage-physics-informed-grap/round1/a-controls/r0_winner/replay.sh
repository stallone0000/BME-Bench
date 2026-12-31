set -eu
# item_7
python3 - <<'PY'
from pathlib import Path
p = Path("main.py")
p.write_text(p.read_text().split("# --- implementation ---\n")[0] + """# --- implementation ---
def _quadratic_features(points):
    x, y, z = points.T
    return np.column_stack((np.ones(len(x)), x, y, z,
                            x*x, x*y, x*z, y*y, y*z, z*z))


def background(data):
    \"\"\"Fit a shared quadratic drift using robust stationary-tissue residuals.\"\"\"
    valid = np.isfinite(data.static).all(axis=1) & np.isfinite(data.static_pos).all(axis=1)
    points, samples = data.static_pos[valid], data.static[valid]
    if not len(points):
        return np.zeros_like(data.pos)

    center = points.mean(axis=0)
    scale = np.maximum(points.std(axis=0), 1e-12)
    design = _quadratic_features((points - center) / scale)
    evaluation = _quadratic_features((data.pos - center) / scale)
    if len(points) < design.shape[1]:
        design = design[:, :4]
        evaluation = evaluation[:, :4]

    coeff = np.linalg.lstsq(design, samples, rcond=1e-9)[0]
    best = np.median(np.linalg.norm(design @ coeff - samples, axis=1))
    subset_size = 2 * design.shape[1]
    if len(points) > subset_size and best > 1e-12:
        rng = np.random.default_rng(5703)
        for _ in range(24):
            subset = rng.choice(len(points), subset_size, replace=False)
            candidate = np.linalg.lstsq(design[subset], samples[subset], rcond=1e-9)[0]
            score = np.median(np.linalg.norm(design @ candidate - samples, axis=1))
            if score < best:
                coeff, best = candidate, score

    for _ in range(8):
        residual = np.linalg.norm(design @ coeff - samples, axis=1)
        noise = max(np.median(residual) / 1.538, 1e-12)
        weight = np.maximum(1.0 - (residual / (4.8 * noise))**2, 0.0)
        if np.count_nonzero(weight) < design.shape[1]:
            break
        coeff = np.linalg.lstsq(design * weight[:, None],
                                samples * weight[:, None], rcond=1e-9)[0]
    return evaluation @ coeff
""")
PY
# item_7
python3 - <<'PY'
from pathlib import Path
p = Path("transforms/fem.py")
p.write_text(p.read_text().split("# --- implementation ---\n")[0])
PY
# item_7
cat >> transforms/fem.py <<'PY'
# --- implementation ---
from scipy.linalg import cho_factor, cho_solve
from scipy.special import eval_jacobi
from numpy.polynomial.legendre import legder, leggauss, legvander


def _disk_modes(uv, modes, derivatives=False):
    """Real disk polynomials with a zero trace on the lateral wall."""
    x, y = uv.T
    r2 = x*x + y*y
    wall_factor = 1.0 - r2
    point = x + 1j*y
    harmonics = [point**m for m in range(8)]
    value = np.empty((len(uv), len(modes)))
    dx = np.empty_like(value) if derivatives else None
    dy = np.empty_like(value) if derivatives else None
    for i, (m, j, sine) in enumerate(modes):
        harmonic = harmonics[m].imag if sine else harmonics[m].real
        radial = eval_jacobi(j, 2, m, 2*r2 - 1)
        norm2 = (j+1)*(j+2) / ((2*j+m+3)*(j+m+1)*(j+m+2))
        scale = np.sqrt((2 if m else 1) / norm2)
        value[:, i] = scale * wall_factor * radial * harmonic
        if derivatives:
            radial_derivative = -radial
            if j:
                radial_derivative += (wall_factor * (j+m+3)
                                      * eval_jacobi(j-1, 3, m+1, 2*r2 - 1))
            derivative = m * harmonics[m-1] if m else np.zeros_like(point)
            hx = derivative.imag if sine else derivative.real
            hy = derivative.real if sine else -derivative.imag
            dx[:, i] = scale * (2*x*radial_derivative*harmonic + wall_factor*radial*hx)
            dy[:, i] = scale * (2*y*radial_derivative*harmonic + wall_factor*radial*hy)
    return value, dx, dy


def _spectral_terms(modes, transverse, z_count):
    terms = []
    deviations = []
    for i, (m, j, _) in enumerate(modes):
        degree = m + 2*j
        if transverse:
            max_order = max(2, 8 - degree)
            spatial_scale = 0.18 / (1 + (degree / 2.2)**2)
        else:
            if i == 0:
                continue
            max_order = max(2, 9 - degree)
            spatial_scale = (0.44 if m == 0 else 0.23) / (1 + (degree / 3.1)**3)
        for order in range(min(max_order + 1, z_count)):
            terms.append((i, order))
            axial_scale = 1 / (1 + (order / 3.5)**4)
            if m == 0 and not transverse and order:
                axial_scale *= 0.75
            deviations.append(spatial_scale * axial_scale)
    spatial, axial = np.asarray(terms).T
    return spatial, axial, np.asarray(deviations)


def _axial_modes(z, center, half_length, order):
    coordinate = (z - center) / half_length
    values = legvander(coordinate, order)
    scale = np.sqrt(2*np.arange(order + 1) + 1)
    return values * scale


def _continuity_penalty(data, modes, transverse, axial, disk_mean, center, half_length):
    # Integrate the physical divergence in moving disk coordinates.
    r2, wr = leggauss(6)
    theta = 2*np.pi*np.arange(16)/16
    radius = np.sqrt((r2 + 1)/2)[:, None]
    uv = np.column_stack(((radius*np.cos(theta)).ravel(),
                          (radius*np.sin(theta)).ravel()))
    weight = np.repeat(wr / (2*len(theta)), len(theta))
    disk, dx, dy = _disk_modes(uv, modes, derivatives=True)
    int_z, z_weight = leggauss(min(12, len(data.z) + 2))
    z = center + half_length*int_z
    order = max(transverse[1].max(), axial[1].max())
    legendre = _axial_modes(z, center, half_length, order)
    derivative = legvander(int_z, order-1) @ legder(np.eye(order+1))
    derivative *= np.sqrt(2*np.arange(order+1)+1)/half_length
    radius_z = np.interp(z, data.z, data.radius)
    t_mode, t_order, _ = transverse
    a_mode, a_order, _ = axial
    t_x = dx[None, :, t_mode] * legendre[:, None, t_order]
    t_y = dy[None, :, t_mode] * legendre[:, None, t_order]
    a_z = ((disk[:, a_mode] - disk[:, :1]*disk_mean[a_mode])[None, :, :]
           * (radius_z[:, None]*derivative[:, a_order])[:, None, :])
    div = np.concatenate((t_x, t_y, a_z), axis=2)
    div *= np.sqrt(z_weight[:, None, None]*weight[None, :, None]/2)
    integrated = div.reshape(-1, div.shape[-1])
    return integrated.T @ integrated


def _fit_step(t, a, slope, target, weight, penalty):
    """Solve the weighted joint fit in the local scanner basis."""
    xx, yy = slope.T
    t_weighted = t.T * weight
    a_weighted = a.T * weight
    common = t_weighted @ t
    axial_normal = (a_weighted * (1 + xx*xx + yy*yy)) @ a
    cross_x = (t_weighted * xx) @ a
    cross_y = (t_weighted * yy) @ a
    n = t.shape[1]
    normal = penalty.copy()
    normal[:n, :n] += common
    normal[n:2*n, n:2*n] += common
    normal[2*n:, 2*n:] += axial_normal
    normal[:n, 2*n:] += cross_x
    normal[n:2*n, 2*n:] += cross_y
    tx, ty, tz = target.T
    rhs = np.concatenate((t_weighted @ tx, t_weighted @ ty,
                          a_weighted @ (tz + xx*tx + yy*ty)))
    return cho_solve(cho_factor(normal, check_finite=False), rhs, check_finite=False)


def _local_field(t, a, slope, base, coeff):
    n = t.shape[1]
    axial = base + a @ coeff[2*n:]
    transverse = np.column_stack((t @ coeff[:n], t @ coeff[n:2*n]))
    return np.column_stack((transverse + slope*axial[:, None], axial))


def _bounded_flux_field(local, data, mean_speed):
    """Enforce wall values and keep each section on its flux hyperplane."""
    local[data.wall] = 0
    for k, speed in enumerate(mean_speed):
        inside = (data.section == k) & ~data.wall
        vectors = local[inside]
        vectors[:, 2] += (data.flux - data.area[inside] @ vectors[:, 2]) / data.area[inside].sum()
        limit = 2.5 - 1e-12
        if np.any(np.linalg.norm(vectors, axis=1) > limit):
            center = np.array([0., 0., speed])
            direction = vectors - center
            squared = np.sum(direction**2, axis=1)
            dot = speed * direction[:, 2]
            excess = max(limit**2 - speed**2, 0.)
            active = squared > 0
            fraction = (np.sqrt(dot[active]**2 + squared[active]*excess)
                        - dot[active]) / squared[active]
            vectors = center + min(1., fraction.min(initial=1.)) * direction
        local[inside] = vectors
    return local @ data.axes.T


def reconstruct(data, corrected):
    """Recover physical velocities with a robust joint spectral fit."""
    section = data.section
    mean_speed = data.flux / (np.pi*data.radius**2)
    center = (data.z[0] + data.z[-1])/2
    half_length = max((data.z[-1] - data.z[0])/2, 1e-6)
    modes = [(m, (degree-m)//2, sine)
             for degree in range(9) for m in range(degree % 2, min(degree, 7)+1, 2)
             for sine in range(2 if m else 1)]
    transverse_modes = [mode for mode in modes if mode[0] + 2*mode[1] <= 6]
    transverse = _spectral_terms(transverse_modes, True, max(len(data.z), 2))
    axial = _spectral_terms(modes, False, max(len(data.z), 2))
    disk, _, _ = _disk_modes(data.uv, modes)
    disk[data.wall] = 0
    flux_weight = data.area / (np.pi*data.radius[section]**2)
    moments = np.zeros((len(data.z), len(modes)))
    np.add.at(moments, section, flux_weight[:, None]*disk)
    base = disk[:, 0] / np.maximum(moments[section, 0], 1e-12)
    disk_mean = np.zeros(len(modes))
    for i, (m, j, _) in enumerate(modes):
        if m == 0:
            # Disk integral of (1-r²) P_j^(2,0)(2r²-1).
            disk_mean[i] = np.sqrt((2*j+3)/((j+1)*(j+2))) * np.sqrt(3)/2

    legendre = _axial_modes(data.z, center, half_length,
                            max(transverse[1].max(), axial[1].max()))[section]
    t_mode, t_order, t_deviation = transverse
    a_mode, a_order, a_deviation = axial
    t = disk[:, t_mode] * legendre[:, t_order]
    a = (disk[:, a_mode] - base[:, None]*moments[section[:, None], a_mode]) * legendre[:, a_order]

    response = data.gain * mean_speed[section]
    measured = np.isfinite(corrected).all(axis=2) & ~data.wall[:, None]
    active = measured.any(axis=1)
    if not active.any():
        local = _local_field(t, a, data.slope, base,
                             np.zeros(2*t.shape[1] + a.shape[1]))
        return _bounded_flux_field(local*mean_speed[section, None], data, mean_speed)

    t_fit, a_fit, slope = t[active], a[active], data.slope[active]
    response_fit, noise = response[active], np.maximum(data.sigma[active], 1e-8)
    observations = np.where(measured[active, :, None], corrected[active], 0.)
    valid = measured[active]
    base_vector = np.column_stack((slope, np.ones(len(slope)))) * base[active, None]
    deviation = np.concatenate((t_deviation, t_deviation, a_deviation))
    div = _continuity_penalty(data, modes, transverse, axial, disk_mean,
                              center, half_length)
    prior = np.diag(1 / deviation**2)
    prior += 3800. * div

    coeff = np.zeros(len(deviation))
    period = 2*data.venc
    nominal = noise[:, None]*np.array([1., 2.1])
    for use_wrapped, uncertainty in [(False, .40), (False, .19), (False, .085),
                                     (True, .16), (True, .085), (True, .04),
                                     (True, .018), (True, 0.), (True, 0.)]:
        pred = _local_field(t_fit, a_fit, slope, base[active], coeff)
        pred_scanner = (pred @ data.axes.T) * response_fit[:, None]
        error = observations - pred_scanner[:, None, :]
        error[:, 0] -= period * np.rint(error[:, 0]/period)
        scale = np.hypot(nominal, uncertainty*response_fit[:, None])
        standardized = np.sum(error**2, axis=2) / scale**2
        if uncertainty:
            robust = 1 / (1 + (standardized/16)**2)
        else:
            robust = 1 / (1 + np.exp(np.clip((standardized - 23.)/2, -60, 60)))
        weight = robust * valid * (response_fit[:, None]/scale)**2
        if not use_wrapped:
            weight[:, 0] = 0
        total = weight.sum(axis=1)
        unwrapped = error + pred_scanner[:, None, :]
        target = np.einsum('nc,ncd->nd', weight, unwrapped) @ data.axes
        target /= np.maximum(total * response_fit, 1e-100)[:, None]
        target -= base_vector
        coeff = _fit_step(t_fit, a_fit, slope, target, total, prior)

    local = _local_field(t, a, data.slope, base, coeff)*mean_speed[section, None]
    return _bounded_flux_field(local, data, mean_speed)
PY
# item_13
python3 - <<'PY'
from pathlib import Path
p=Path('transforms/fem.py')
s=p.read_text().replace('return cho_solve(cho_factor(normal, check_finite=False), rhs, check_finite=False)','factor = cho_factor(normal, check_finite=False)\n    return cho_solve(factor, rhs, check_finite=False), factor')
s=s.replace('def _local_field(','''def _mode_groups(modes, terms):
    spatial, axial, _ = terms
    harmonic = np.array([m for m, _, _ in modes])[spatial]
    radial = np.array([j for _, j, _ in modes])[spatial]
    band = np.minimum(axial // 3, 2)
    return 100*harmonic + 10*radial + band


def _adapt_prior(coeff, factor, deviation, groups, multiplier):
    # Group nearby spectral coefficients. Use posterior energy so poorly
    # observed modes do not masquerade as evidence for a smaller variance.
    covariance = cho_solve(factor, np.eye(len(coeff)), check_finite=False)
    energy = (coeff**2 + covariance.diagonal()) / deviation**2
    totals = np.bincount(groups, weights=energy, minlength=len(multiplier))
    count = np.bincount(groups, minlength=len(multiplier))
    updated = np.clip((totals + 0.65) / (count + 2.5), 0.07, 12.)
    return 0.2*multiplier + 0.8*updated


def _local_field(''')
s=s.replace('    prior = np.diag(1 / deviation**2)\n    prior += 3800. * div','''    t_groups = _mode_groups(transverse_modes, transverse)
    a_groups = _mode_groups(modes, axial)
    _, groups = np.unique(np.r_[t_groups, t_groups, a_groups + 1000], return_inverse=True)
    multiplier = np.ones(groups.max() + 1)
    divergence_weight = 21000.
    prior = divergence_weight * div''')
s=s.replace('(True, .018), (True, 0.), (True, 0.)]:','(True, .018), (True, 0.), (True, 0.),\n                                     (True, 0.), (True, 0.)]:')
s=s.replace('        coeff = _fit_step(t_fit, a_fit, slope, target, total, prior)','''        penalty = prior.copy()
        penalty.flat[::len(deviation)+1] += 1 / (deviation**2 * multiplier[groups])
        coeff, factor = _fit_step(t_fit, a_fit, slope, target, total, penalty)
        if use_wrapped and uncertainty <= .04:
            multiplier = _adapt_prior(coeff, factor, deviation, groups, multiplier)''')
p.write_text(s)
PY
# item_16
python3 - <<'PY'
from pathlib import Path
p=Path('transforms/fem.py')
s=p.read_text()
s=s.replace('def _adapt_prior(coeff, factor, deviation, groups, multiplier):','def _adapt_prior(coeff, covariance, deviation, groups, multiplier):')
s=s.replace('    covariance = cho_solve(factor, np.eye(len(coeff)), check_finite=False)\n    energy','    energy')
s=s.replace('(totals + 0.65) / (count + 2.5)','(totals + 0.55) / (count + 3.5)')
s=s.replace('    divergence_weight = 21000.\n    prior = divergence_weight * div','    divergence_weight = 10000.\n    identity = np.eye(len(deviation))')
s=s.replace('    for use_wrapped, uncertainty in [(False, .40), (False, .19), (False, .085),\n                                     (True, .16), (True, .085), (True, .04),\n                                     (True, .018), (True, 0.), (True, 0.),\n                                     (True, 0.), (True, 0.)]:','''    schedule = [(False, .40), (False, .19), (False, .085),
                (True, .16), (True, .085), (True, .04),
                (True, .018), (True, 0.), (True, 0.),
                (True, 0.), (True, 0.), (True, 0.)]
    for step, (use_wrapped, uncertainty) in enumerate(schedule):''')
s=s.replace('''            robust = 1 / (1 + np.exp(np.clip((standardized - 23.)/2, -60, 60)))''','''            nearest = error[:, 0].copy()
            alternate = nearest - np.copysign(period, nearest)
            likelihood_ratio = np.exp(-0.5 * (alternate**2 - nearest**2)
                                      / nominal[:, :1]**2)
            error[:, 0] += (alternate - nearest) * likelihood_ratio / (1 + likelihood_ratio)
            log_density = 0.5*standardized
            log_density[:, 0] -= np.log1p(likelihood_ratio).sum(axis=1)
            log_odds = log_density - np.array([11.5, 11.5])
            log_odds[:, 0] = log_density[:, 0] + np.clip(
                np.log(0.10) + 3*np.log(np.sqrt(2*np.pi)*nominal[:, 0]/period),
                -13., -5.)
            robust = 1 / (1 + np.exp(np.clip(log_odds, -60, 60)))''')
s=s.replace('''        penalty = prior.copy()
        penalty.flat[::len(deviation)+1] += 1 / (deviation**2 * multiplier[groups])
        coeff, factor = _fit_step(t_fit, a_fit, slope, target, total, penalty)
        if use_wrapped and uncertainty <= .04:
            multiplier = _adapt_prior(coeff, factor, deviation, groups, multiplier)''','''        penalty = divergence_weight * div
        penalty.flat[::len(deviation)+1] += 1 / (deviation**2 * multiplier[groups])
        coeff, factor = _fit_step(t_fit, a_fit, slope, target, total, penalty)
        if 5 <= step < len(schedule) - 1:
            covariance = cho_solve(factor, identity, check_finite=False)
            if step >= 6:
                prior_factor = cho_factor(penalty, check_finite=False)
                prior_covariance = cho_solve(prior_factor, identity, check_finite=False)
                resolved = np.sum(div * (prior_covariance - covariance))
                energy = coeff @ div @ coeff
                ratio = np.clip(resolved / max(energy, 1e-12), 0.2, 4.)
                divergence_weight = np.clip(divergence_weight * ratio**0.8, 800., 180000.)
            multiplier = _adapt_prior(coeff, covariance, deviation, groups, multiplier)''')
p.write_text(s)
PY
# item_19
python3 - <<'PY'
from pathlib import Path
p=Path('transforms/fem.py')
s=p.read_text()
s=s.replace('def _bounded_flux_field(','''def _seed_radial_profile(coeff, t, a, slope, base, response, observations,
                         valid, nominal, axes, period, radial_column):
    # Compare plausible mean profile shapes before assigning low-range wraps.
    pred = _local_field(t, a, slope, base, coeff) @ axes.T
    direction = np.column_stack((slope, np.ones(len(slope)))) @ axes.T
    direction *= (response*a[:, radial_column])[:, None]
    residual = observations - (pred*response[:, None])[:, None, :]
    scale = np.hypot(nominal, .06*response[:, None])
    candidates = np.r_[0., np.arange(-0.48, 0.49, 0.04)]
    score = np.empty(len(candidates))
    for i, change in enumerate(candidates):
        error = residual - change*direction[:, None, :]
        error[:, 0] -= period * np.rint(error[:, 0]/period)
        distance = np.sum(error**2, axis=2) / scale**2
        score[i] = np.sum(valid * np.log1p(distance/6.)) + 2.*change**2
    coeff[2*t.shape[1] + radial_column] += candidates[np.argmin(score)]


def _bounded_flux_field(''')
s=s.replace('    for step, (use_wrapped, uncertainty) in enumerate(schedule):\n        pred', '''    radial_mode = modes.index((0, 1, 0))
    radial_column = np.flatnonzero((a_mode == radial_mode) & (a_order == 0))[0]
    for step, (use_wrapped, uncertainty) in enumerate(schedule):
        if step == 3:
            _seed_radial_profile(coeff, t_fit, a_fit, slope, base[active], response_fit,
                                 observations, valid, nominal, data.axes, period, radial_column)
        pred''')
s=s.replace('''        penalty.flat[::len(deviation)+1] += 1 / (deviation**2 * multiplier[groups])''','''        precision = 1 / (deviation**2 * multiplier[groups])
        if step < 5:
            orders = np.r_[t_order, t_order, a_order]
            precision *= 1 + 0.8*(orders / 3)**4
        penalty.flat[::len(deviation)+1] += precision''')
p.write_text(s)
PY
# item_22
python3 - <<'PY'
from pathlib import Path
p=Path('main.py')
s=p.read_text().replace('subset_size = 2 * design.shape[1]', 'subset_size = design.shape[1] + 5').replace('for _ in range(24):','for _ in range(36):')
p.write_text(s)
p=Path('transforms/fem.py')
s=p.read_text().replace('from scipy.linalg import cho_factor, cho_solve\nfrom scipy.special import eval_jacobi\nfrom numpy.polynomial.legendre import legder, leggauss, legvander','from numpy.polynomial.legendre import legder, leggauss, legvander\nfrom scipy.linalg import cho_factor, cho_solve\nfrom scipy.special import eval_jacobi')
s=s.replace('    radial_mode = modes.index((0, 1, 0))','    orders = np.r_[t_order, t_order, a_order]\n    radial_mode = modes.index((0, 1, 0))')
s=s.replace('            orders = np.r_[t_order, t_order, a_order]\n','')
s=s.replace('            log_odds = log_density - np.array([11.5, 11.5])','            log_odds = log_density - 11.5')
s=s.replace('            if step >= 6:\n                prior_factor', '            if step >= 6:\n                # Estimate the divergence variance from modes resolved by the data.\n                prior_factor')
p.write_text(s)
PY
