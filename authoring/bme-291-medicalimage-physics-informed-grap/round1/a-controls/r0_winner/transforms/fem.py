"""CPU neighborhood operators. Edges are grouped by evaluation node."""
import numpy as np


def scatter(values, index, dim, reduce):
    assert dim == 0 and reduce == "mean"
    return values.reshape(-1, 13, *values.shape[1:]).mean(axis=1)


def compute_jacobian(pos, edge_index, field):
    field_diff = field[edge_index[1]] - field[edge_index[0]]
    pos_diff = pos[edge_index[1]] - pos[edge_index[0]]

    pos_distance = np.maximum(np.linalg.norm(pos_diff, axis=-1, keepdims=True), 1e-16)

    jacobian = scatter(
        (field_diff / pos_distance)[:, :, None] * (pos_diff / pos_distance)[:, None, :],
        edge_index[0],
        dim=0,
        reduce="mean",
    )

    return jacobian


def compute_laplacian(pos, edge_index, jacobian):
    jacobian_diff = jacobian[edge_index[1]] - jacobian[edge_index[0]]
    pos_diff = pos[edge_index[1]] - pos[edge_index[0]]

    pos_distance = np.maximum(np.linalg.norm(pos_diff, axis=-1, keepdims=True), 1e-16)

    laplacian = np.sum(
        scatter(
            (jacobian_diff / pos_distance[:, :, None])
            * (pos_diff / pos_distance)[:, None, :],
            edge_index[0],
            dim=0,
            reduce="mean",
        ),
        axis=-1,
    )

    return laplacian


# --- implementation ---
from numpy.polynomial.legendre import legder, leggauss, legvander
from scipy.linalg import cho_factor, cho_solve
from scipy.special import eval_jacobi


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
    factor = cho_factor(normal, check_finite=False)
    return cho_solve(factor, rhs, check_finite=False), factor


def _mode_groups(modes, terms):
    spatial, axial, _ = terms
    harmonic = np.array([m for m, _, _ in modes])[spatial]
    radial = np.array([j for _, j, _ in modes])[spatial]
    band = np.minimum(axial // 3, 2)
    return 100*harmonic + 10*radial + band


def _adapt_prior(coeff, covariance, deviation, groups, multiplier):
    # Group nearby spectral coefficients. Use posterior energy so poorly
    # observed modes do not masquerade as evidence for a smaller variance.
    energy = (coeff**2 + covariance.diagonal()) / deviation**2
    totals = np.bincount(groups, weights=energy, minlength=len(multiplier))
    count = np.bincount(groups, minlength=len(multiplier))
    updated = np.clip((totals + 0.55) / (count + 3.5), 0.07, 12.)
    return 0.2*multiplier + 0.8*updated


def _local_field(t, a, slope, base, coeff):
    n = t.shape[1]
    axial = base + a @ coeff[2*n:]
    transverse = np.column_stack((t @ coeff[:n], t @ coeff[n:2*n]))
    return np.column_stack((transverse + slope*axial[:, None], axial))


def _seed_radial_profile(coeff, t, a, slope, base, response, observations,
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
    t_groups = _mode_groups(transverse_modes, transverse)
    a_groups = _mode_groups(modes, axial)
    _, groups = np.unique(np.r_[t_groups, t_groups, a_groups + 1000], return_inverse=True)
    multiplier = np.ones(groups.max() + 1)
    divergence_weight = 10000.
    identity = np.eye(len(deviation))

    coeff = np.zeros(len(deviation))
    period = 2*data.venc
    nominal = noise[:, None]*np.array([1., 2.1])
    schedule = [(False, .40), (False, .19), (False, .085),
                (True, .16), (True, .085), (True, .04),
                (True, .018), (True, 0.), (True, 0.),
                (True, 0.), (True, 0.), (True, 0.)]
    orders = np.r_[t_order, t_order, a_order]
    radial_mode = modes.index((0, 1, 0))
    radial_column = np.flatnonzero((a_mode == radial_mode) & (a_order == 0))[0]
    for step, (use_wrapped, uncertainty) in enumerate(schedule):
        if step == 3:
            _seed_radial_profile(coeff, t_fit, a_fit, slope, base[active], response_fit,
                                 observations, valid, nominal, data.axes, period, radial_column)
        pred = _local_field(t_fit, a_fit, slope, base[active], coeff)
        pred_scanner = (pred @ data.axes.T) * response_fit[:, None]
        error = observations - pred_scanner[:, None, :]
        error[:, 0] -= period * np.rint(error[:, 0]/period)
        scale = np.hypot(nominal, uncertainty*response_fit[:, None])
        standardized = np.sum(error**2, axis=2) / scale**2
        if uncertainty:
            robust = 1 / (1 + (standardized/16)**2)
        else:
            nearest = error[:, 0].copy()
            alternate = nearest - np.copysign(period, nearest)
            likelihood_ratio = np.exp(-0.5 * (alternate**2 - nearest**2)
                                      / nominal[:, :1]**2)
            error[:, 0] += (alternate - nearest) * likelihood_ratio / (1 + likelihood_ratio)
            log_density = 0.5*standardized
            log_density[:, 0] -= np.log1p(likelihood_ratio).sum(axis=1)
            log_odds = log_density - 11.5
            log_odds[:, 0] = log_density[:, 0] + np.clip(
                np.log(0.10) + 3*np.log(np.sqrt(2*np.pi)*nominal[:, 0]/period),
                -13., -5.)
            robust = 1 / (1 + np.exp(np.clip(log_odds, -60, 60)))
        weight = robust * valid * (response_fit[:, None]/scale)**2
        if not use_wrapped:
            weight[:, 0] = 0
        total = weight.sum(axis=1)
        unwrapped = error + pred_scanner[:, None, :]
        target = np.einsum('nc,ncd->nd', weight, unwrapped) @ data.axes
        target /= np.maximum(total * response_fit, 1e-100)[:, None]
        target -= base_vector
        penalty = divergence_weight * div
        precision = 1 / (deviation**2 * multiplier[groups])
        if step < 5:
            precision *= 1 + 0.8*(orders / 3)**4
        penalty.flat[::len(deviation)+1] += precision
        coeff, factor = _fit_step(t_fit, a_fit, slope, target, total, penalty)
        if 5 <= step < len(schedule) - 1:
            covariance = cho_solve(factor, identity, check_finite=False)
            if step >= 6:
                # Estimate the divergence variance from modes resolved by the data.
                prior_factor = cho_factor(penalty, check_finite=False)
                prior_covariance = cho_solve(prior_factor, identity, check_finite=False)
                resolved = np.sum(div * (prior_covariance - covariance))
                energy = coeff @ div @ coeff
                ratio = np.clip(resolved / max(energy, 1e-12), 0.2, 4.)
                divergence_weight = np.clip(divergence_weight * ratio**0.8, 800., 180000.)
            multiplier = _adapt_prior(coeff, covariance, deviation, groups, multiplier)

    local = _local_field(t, a, data.slope, base, coeff)*mean_speed[section, None]
    return _bounded_flux_field(local, data, mean_speed)
