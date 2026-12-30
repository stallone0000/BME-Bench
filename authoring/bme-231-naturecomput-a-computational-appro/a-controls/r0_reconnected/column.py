"""Local cortical column. Public units are Hz, ms and pA."""
import numpy
from scipy import special as sp_spec

P_e = [-0.05017034,  0.00451531, -0.00794377, -0.00208418, -0.00054697,
        0.00341614, -0.01156433,  0.00194753,  0.00274079, -0.01066769]
P_i = [-0.05184978,  0.0061593 , -0.01403522,  0.00166511, -0.0020559 ,
        0.00318432, -0.03112775,  0.00656668,  0.00171829, -0.04516385]


def get_fluct_regime_vars(Fe, Fi, Fe_ext, Fi_ext, W, Q_e, tau_e, E_e, Q_i, tau_i, E_i, g_L, C_m, E_L, N_tot, p_connect_e, p_connect_i, g, K_ext_e, K_ext_i):
    fe = (Fe + 1e-06) * (1.0 - g) * p_connect_e * N_tot + Fe_ext * K_ext_e
    fi = (Fi + 1e-06) * g * p_connect_i * N_tot + Fi_ext * K_ext_i
    mu_Ge, mu_Gi = (Q_e * tau_e * fe, Q_i * tau_i * fi)
    mu_G = g_L + mu_Ge + mu_Gi
    T_m = C_m / mu_G
    mu_V = (mu_Ge * E_e + mu_Gi * E_i + g_L * E_L - W) / mu_G
    U_e, U_i = (Q_e / mu_G * (E_e - mu_V), Q_i / mu_G * (E_i - mu_V))
    sigma_V = numpy.sqrt(fe * (U_e * tau_e) ** 2 / (2.0 * (tau_e + T_m)) + fi * (U_i * tau_i) ** 2 / (2.0 * (tau_i + T_m)))
    T_V_numerator = fe * (U_e * tau_e) ** 2 + fi * (U_i * tau_i) ** 2
    T_V_denominator = fe * (U_e * tau_e) ** 2 / (tau_e + T_m) + fi * (U_i * tau_i) ** 2 / (tau_i + T_m)
    T_V = T_V_numerator / T_V_denominator
    return (mu_V, sigma_V, T_V)


def threshold_func(muV, sigmaV, TvN, P0, P1, P2, P3, P4, P5, P6, P7, P8, P9):
    muV0, DmuV0 = (-60.0, 10.0)
    sV0, DsV0 = (4.0, 6.0)
    TvN0, DTvN0 = (0.5, 1.0)
    V = (muV - muV0) / DmuV0
    S = (sigmaV - sV0) / DsV0
    T = (TvN - TvN0) / DTvN0
    return P0 + P1 * V + P2 * S + P3 * T + P4 * V ** 2 + P5 * S ** 2 + P6 * T ** 2 + P7 * V * S + P8 * V * T + P9 * S * T


def estimate_firing_rate(muV, sigmaV, Tv, Vthre):
    return sp_spec.erfc((Vthre - muV) / (numpy.sqrt(2) * sigmaV)) / (2 * Tv)

def TF(fe, fi, fe_ext, W, P, E_L, tau_e, tau_i):
    mu_V, sigma_V, T_V = get_fluct_regime_vars(
        fe, fi, fe_ext, 0., W, 1.5, tau_e, 0., 5., tau_i, -80.,
        10., 200., E_L, 10000, 0.05, 0.05, 0.2, 400, 0)
    V_thre = threshold_func(mu_V, sigma_V, T_V*10./200., *P)
    V_thre *= 1e3
    return estimate_firing_rate(mu_V, sigma_V, T_V, V_thre)


def advance(state, theta, drive):
    """Simultaneous 2.5 ms update. Each argument may contain broadcast arrays."""
    e, i, W_e = state
    tau_e, tau_i, b_e, tonic = theta
    E, I = e * .001, i * .001
    external = numpy.maximum(0., drive + tonic) * .001
    dE = (TF(E, I, external, W_e, P_e, -64., tau_e, tau_i) - E) / 20.
    dI = (TF(E, I, external, 0., P_i, -65., tau_e, tau_i) - I) / 20.
    dW = -W_e / 500. + b_e * E
    return e + 2500.*dE, i + 2500.*dI, W_e + 2.5*dW


import math
from types import FunctionType

import numba
from numba.extending import overload, register_jitable
from threadpoolctl import threadpool_limits


@overload(sp_spec.erfc)
def _scalar_erfc(value):
    def implementation(value):
        return math.erfc(value)
    return implementation


for _function in (get_fluct_regime_vars, threshold_func, estimate_firing_rate, TF):
    register_jitable(_function)

# Numba requires tuple constants for the starred threshold coefficients.
# Compile the supplied operator with its original code and coefficient values.
_scalar_advance = numba.njit(error_model="numpy")(FunctionType(
    advance.__code__, dict(globals(), P_e=tuple(P_e), P_i=tuple(P_i))
))


@numba.njit(parallel=True)
def _recordings(first, parameters, drive, readout):
    regions, variations, sweeps, _ = first.shape
    frames = drive.shape[-1] // 2
    predicted = numpy.empty((regions, variations, sweeps, 2, frames))
    for region in numba.prange(regions):
        for variation in range(variations):
            tau_e, tau_i, increment, tonic = parameters[region, variation]
            theta = (tau_e, tau_i, increment, tonic)
            for sweep in range(sweeps):
                e, i, w = first[region, variation, sweep]
                for frame in range(frames):
                    if frame != 0:
                        e, i, w = _scalar_advance(
                            (e, i, w), theta, drive[region, sweep, 2 * frame]
                        )
                    e, i, w = _scalar_advance(
                        (e, i, w), theta, drive[region, sweep, 2 * frame + 1]
                    )
                    log_e, log_i = math.log1p(e), math.log1p(i)
                    for channel in range(2):
                        predicted[region, variation, sweep, channel, frame] = (
                            readout[region, sweep, channel, 0] * log_e
                            + readout[region, sweep, channel, 1] * log_i
                        )
    return predicted


def _predict(z, mean, spread, initial, drive, readout, differentiate):
    delta = 0.0002
    if differentiate:
        candidates = z[:, None, :] + delta * numpy.vstack(
            (numpy.zeros(4), numpy.eye(4))
        )
    else:
        candidates = z[:, None, :]
    return _forward(candidates, mean, spread, initial, drive, readout), delta


def _forward(candidates, mean, spread, initial, drive, readout):
    parameters = mean[:, None, :] + spread[:, None, :] * numpy.tanh(0.7 * candidates)
    first = advance(
        tuple(initial[:, None, :, :].transpose(3, 0, 1, 2)),
        tuple(parameters[:, :, None, :].transpose(3, 0, 1, 2)),
        drive[:, None, :, 0],
    )
    prediction = _recordings(numpy.stack(first, axis=-1), parameters, drive, readout)
    return prediction


@numba.njit(parallel=True)
def _detector_fit(prediction, obs, time, precision, scale, delta):
    """Marginalize each drift line with a Gaussian variational approximation."""
    regions, variations, sweeps, _, frames = prediction.shape
    values = numpy.zeros(regions)
    gradients = numpy.zeros((regions, 4))
    hessians = numpy.zeros((regions, 4, 4))
    narrow = 1.0 / (scale * scale)
    wide = 0.01
    log_odds = math.log((0.945 / scale) / (0.055 / 10.0))
    for region in numba.prange(regions):
        p0, p1 = precision[region]
        indices = numpy.empty(frames, dtype=numpy.int64)
        residual = numpy.empty(frames)
        weights = numpy.empty(frames)
        jac = numpy.empty((frames, 4))
        for sweep in range(sweeps):
            count = 0
            for frame in range(frames):
                if math.isfinite(obs[region, sweep, 0, frame]):
                    indices[count] = frame
                    count += 1
            if count == 0:
                continue
            for channel in range(2):
                valid = True
                for j in range(count):
                    frame = indices[j]
                    clean = prediction[region, 0, sweep, channel, frame]
                    valid = valid and math.isfinite(clean)
                    residual[j] = clean - obs[region, sweep, channel, frame]
                    weights[j] = narrow
                if not valid:
                    values[region] = math.inf
                    continue

                # Initialize with a Huber line fit, then infer the mixture
                # responsibilities and line posterior together.
                offset, slope = 0.0, 0.0
                c00, c01, c11 = 0.0, 0.0, 0.0
                for iteration in range(30):
                    a00, a01, a11 = p0, 0.0, p1
                    b0, b1 = 0.0, 0.0
                    for j in range(count):
                        t = time[indices[j]]
                        x = residual[j] - offset - slope * t
                        if iteration < 4:
                            weight = narrow / max(1.0, abs(x) / (2.5 * scale))
                        else:
                            variance = c00 + t * (2.0 * c01 + t * c11)
                            odds = log_odds - 0.5 * (narrow - wide) * (x * x + variance)
                            probability = 1.0 / (1.0 + math.exp(-max(-60.0, odds)))
                            weight = wide + (narrow - wide) * probability
                        weights[j] = weight
                        a00 += weight
                        a01 += weight * t
                        a11 += weight * t * t
                        b0 += weight * residual[j]
                        b1 += weight * residual[j] * t
                    determinant = a00 * a11 - a01 * a01
                    v00, v01, v11 = a11 / determinant, -a01 / determinant, a00 / determinant
                    new_offset = v00 * b0 + v01 * b1
                    new_slope = v01 * b0 + v11 * b1
                    change = (abs(new_offset - offset) + abs(new_slope - slope)
                              + abs(v00 - c00) + abs(v11 - c11))
                    offset, slope = new_offset, new_slope
                    c00, c01, c11 = v00, v01, v11
                    if iteration >= 6 and change < 0.00005:
                        break

                objective = 0.5 * (p0 * (offset * offset + c00)
                                   + p1 * (slope * slope + c11)
                                   - 2.0 + math.log(determinant / (p0 * p1)))
                for j in range(count):
                    frame = indices[j]
                    t = time[frame]
                    x = residual[j] - offset - slope * t
                    second_moment = x * x + c00 + t * (2.0 * c01 + t * c11)
                    odds = log_odds - 0.5 * (narrow - wide) * second_moment
                    log_normalizer = max(0.0, odds) + math.log1p(math.exp(-abs(odds)))
                    objective += 0.5 * wide * second_moment - log_normalizer
                    residual[j] = x
                values[region] += objective

                if variations == 1:
                    continue
                # The Schur complement removes both line coefficients from
                # the weighted least-squares curvature.
                for j in range(count):
                    frame = indices[j]
                    for p in range(4):
                        jac[j, p] = (
                            prediction[region, p + 1, sweep, channel, frame]
                            - prediction[region, 0, sweep, channel, frame]
                        ) / delta
                for p in range(4):
                    b0, b1 = 0.0, 0.0
                    for j in range(count):
                        weighted = weights[j] * jac[j, p]
                        b0 += weighted
                        b1 += weighted * time[indices[j]]
                        gradients[region, p] += weighted * residual[j]
                    offset_jac = c00 * b0 + c01 * b1
                    slope_jac = c01 * b0 + c11 * b1
                    for other in range(p + 1):
                        value = 0.0
                        for j in range(count):
                            adjusted = jac[j, p] - offset_jac - slope_jac * time[indices[j]]
                            value += weights[j] * jac[j, other] * adjusted
                        hessians[region, p, other] += value
                        if other != p:
                            hessians[region, other, p] += value
    return values, gradients, hessians


def _loss(prediction, delta, obs, time, precision, scale, regional, modes):
    values, gradient, curvature = _detector_fit(prediction, obs, time, precision, scale, delta)
    subjects, regions, _ = regional.shape
    objective = (
        values.reshape(subjects, regions).sum(axis=1)
        + 0.5 * numpy.sum(regional ** 2, axis=(1, 2))
        + 0.5 * numpy.sum(modes ** 2, axis=(1, 2))
    )
    return objective, gradient.reshape(regional.shape), curvature.reshape(subjects, regions, 4, 4)


def _spatial_system(basis, effective):
    subjects, regions, rank = basis.shape
    weighted_basis = (effective[:, :, None, :, :] * basis[..., None, None])
    spatial_matrix = numpy.matmul(
        basis.transpose(0, 2, 1), weighted_basis.reshape(subjects, regions, -1)
    ).reshape(subjects, rank, rank, 4, 4).transpose(0, 1, 3, 2, 4)
    spatial_matrix = spatial_matrix.reshape(subjects, 4 * rank, 4 * rank)
    spatial_matrix += numpy.eye(4 * rank)
    return spatial_matrix


def _update(basis, nugget, regional, modes, gradient, curvature, damping):
    """Solve the spatial Gauss-Newton system by eliminating regional effects."""
    subjects = basis.shape[0]
    identity = numpy.eye(4)
    curvature = curvature + (
        damping[:, None, None, None] * identity
        * (1.0 + numpy.diagonal(curvature, axis1=-2, axis2=-1)[..., None, :])
    )
    regional_matrix = identity + nugget ** 2 * curvature
    inverses = numpy.linalg.solve(regional_matrix, numpy.broadcast_to(identity, regional_matrix.shape))
    effective = inverses @ curvature
    local_gradient = regional + nugget * gradient
    corrected = gradient - nugget * (effective @ local_gradient[..., None])[..., 0]

    spatial_matrix = _spatial_system(basis, effective)
    spatial_gradient = modes + basis.transpose(0, 2, 1) @ corrected
    mode_step = -numpy.linalg.solve(
        spatial_matrix, spatial_gradient.reshape(subjects, -1, 1)
    ).reshape(modes.shape)
    local_step = -(
        inverses @ local_gradient[..., None]
        + nugget * (effective @ (basis @ mode_step)[..., None])
    )[..., 0]
    return local_step, mode_step


def _regional_posterior(center, prior_center, root, nugget, acquisition):
    """Integrate the four-dimensional conditional regional posterior."""
    mean, spread, initial, drive, readout, obs, time, precision = acquisition
    grid = numpy.indices((3, 3, 3, 3)).reshape(4, -1).T
    nodes = math.sqrt(3.0) * (grid - 1)
    log_mass = numpy.log(numpy.array([1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0])[grid]).sum(axis=1)
    offsets = nodes @ root.swapaxes(-1, -2)
    points = center[:, None, :] + offsets
    log_weights = (log_mass + 0.5 * numpy.sum(nodes ** 2, axis=1)
                   - 0.5 * numpy.sum(((points - prior_center[:, None, :]) / nugget) ** 2, axis=-1))
    for start in range(0, len(nodes), 9):
        selection = slice(start, start + 9)
        prediction = _forward(points[:, selection], mean, spread, initial, drive, readout)
        values, _, _ = _detector_fit(
            prediction.reshape(-1, 1, *prediction.shape[2:]),
            numpy.repeat(obs, 9, axis=0), time, numpy.repeat(precision, 9, axis=0),
            1.0, 0.0,
        )
        log_weights[:, selection] -= values.reshape(-1, 9)
    weights = numpy.exp(log_weights - sp_spec.logsumexp(log_weights, axis=1, keepdims=True))
    shift = numpy.einsum("uv,uvp->up", weights, offsets)
    deviations = offsets - shift[:, None, :]
    variance = numpy.einsum("uv,uvp->up", weights, deviations ** 2)
    third = numpy.einsum("uv,uvp->up", weights, deviations ** 3)
    median_adjustment = numpy.clip(third / (6.0 * numpy.maximum(variance, 1e-12)),
                                   -0.25 * numpy.sqrt(variance), 0.25 * numpy.sqrt(variance))
    return center + shift, center + shift - median_adjustment


def _refine(basis, nugget, regional, modes, acquisition):
    subjects = regional.shape[0]
    mean, spread, initial, drive, readout, obs, time, precision = acquisition
    center = basis @ modes + nugget * regional
    prediction, delta = _predict(center.reshape(-1, 4), mean, spread, initial, drive, readout, True)
    _, _, curvature = _loss(prediction, delta, obs, time, precision, 1.0, regional, modes)
    identity = numpy.eye(4)
    precision_matrix = identity + nugget ** 2 * curvature
    inverse = numpy.linalg.solve(precision_matrix, numpy.broadcast_to(identity, precision_matrix.shape))
    root = nugget * numpy.linalg.cholesky(inverse).reshape(-1, 4, 4)
    information = _spatial_system(basis, inverse @ curvature)
    prior_center = basis @ modes
    expectation, _ = _regional_posterior(
        center.reshape(-1, 4), prior_center.reshape(-1, 4), root, nugget, acquisition
    )
    # The conditional mean supplies the score of the regional marginal likelihood.
    expectation = expectation.reshape(center.shape)
    score = modes - (basis.transpose(0, 2, 1) @ (expectation - prior_center)) / nugget ** 2
    step = -numpy.linalg.solve(information, score.reshape(subjects, -1, 1)).reshape(modes.shape)
    spatial_step = basis @ step
    limit = numpy.maximum(1.0, numpy.max(numpy.abs(spatial_step), axis=(1, 2)) / 0.3)
    spatial_step /= limit[:, None, None]
    prior_center += spatial_step
    center = expectation + (inverse @ spatial_step[..., None])[..., 0]
    _, median = _regional_posterior(
        center.reshape(-1, 4), prior_center.reshape(-1, 4), root, nugget, acquisition
    )
    return median


def _calibrate(batch, selection):
    initial = batch["initial"][selection]
    subjects, regions, sweeps, _ = initial.shape
    size = subjects * regions
    basis = batch["basis"][selection]
    nugget = float(batch["nugget"])
    basis = math.sqrt(1.0 - nugget ** 2) * basis
    mean = numpy.repeat(batch["mean"][selection], regions, axis=0)
    spread = numpy.repeat(batch["spread"][selection], regions, axis=0)
    drive = batch["drive"][selection].reshape(size, sweeps, -1)
    initial = initial.reshape(size, sweeps, 3)
    frames = drive.shape[-1] // 2
    time = numpy.linspace(-1.0, 1.0, frames) if frames > 1 else numpy.zeros(frames)
    color = batch["color"][selection].reshape(size, sweeps, 2, 2)
    sensor = batch["sensor"][selection].reshape(size, sweeps, 2, 2)
    readout = numpy.linalg.solve(color, sensor)
    obs = batch["obs"][selection].reshape(size, sweeps, frames, 2)
    obs = numpy.ascontiguousarray(numpy.linalg.solve(color, obs.swapaxes(-1, -2)))
    drift = numpy.repeat(batch["drift"][selection], regions)
    precision = 1.0 / (drift[:, None] * numpy.array([1.6, 0.95])) ** 2

    regional = numpy.zeros((subjects, regions, 4))
    modes = numpy.zeros((subjects, basis.shape[-1], 4))
    for scale, iterations in ((1.65, 7), (1.2, 6), (1.0, 21)):
        damping = numpy.full(subjects, 0.02)
        for _ in range(iterations):
            z = basis @ modes + nugget * regional
            prediction, delta = _predict(z.reshape(size, 4), mean, spread, initial, drive, readout, True)
            objective, gradient, curvature = _loss(
                prediction, delta, obs, time, precision, scale, regional, modes
            )
            pending = numpy.ones(subjects, dtype=bool)
            for _ in range(5):
                local_step, mode_step = _update(
                    basis, nugget, regional, modes, gradient, curvature, damping
                )
                z_step = basis @ mode_step + nugget * local_step
                limit = numpy.maximum(1.0, numpy.max(numpy.abs(z_step), axis=(1, 2)) / 0.8)
                next_regional = regional + local_step / limit[:, None, None]
                next_modes = modes + mode_step / limit[:, None, None]
                active_regions = numpy.repeat(pending, regions)
                trial, _ = _predict(
                    (basis[pending] @ next_modes[pending] + nugget * next_regional[pending]).reshape(-1, 4),
                    mean[active_regions], spread[active_regions], initial[active_regions],
                    drive[active_regions], readout[active_regions], False,
                )
                candidate, _, _ = _loss(
                    trial, delta, obs[active_regions], time, precision[active_regions],
                    scale, next_regional[pending], next_modes[pending],
                )
                improved = pending.copy()
                improved[pending] = candidate < objective[pending] - 1e-9
                regional[improved] = next_regional[improved]
                modes[improved] = next_modes[improved]
                damping[improved] = numpy.maximum(1e-7, damping[improved] * 0.35)
                pending &= ~improved
                if not pending.any():
                    break
                damping[pending] *= 6.0
            if numpy.max(numpy.abs(basis @ modes + nugget * regional - z)) < 0.0001:
                break

    z = _refine(basis, nugget, regional, modes,
                (mean, spread, initial, drive, readout, obs, time, precision))
    return (mean + spread * numpy.tanh(0.7 * z)).reshape(subjects, regions, 4)


def identify(batch):
    """Estimate regional parameters from all isolated-column sweeps."""
    previous_threads = numba.get_num_threads()
    numba.set_num_threads(min(previous_threads, 2))
    try:
        subjects = batch["initial"].shape[0]
        with threadpool_limits(limits=2, user_api="blas"):
            return numpy.concatenate([
                _calibrate(batch, slice(start, start + 36))
                for start in range(0, subjects, 36)
            ])
    finally:
        numba.set_num_threads(previous_threads)

import numpy as np


def _tick(state, pools, pars, u, use, refill):
    x,y = pools
    e = state[0]
    released = x*(1-np.exp(-.0025*use*e))
    nxt = x-released+(1-x-y)*refill, np.exp(-2.5/12)*y+released
    return advance(state,pars,u-.12*e*(1-x)),nxt


def _condition(d, pars, record):
    # Leading dimension indexes simultaneous parameter perturbations.
    v = d['drive'].reshape(-1,*d['drive'].shape[-2:])
    initial = d['initial'].reshape(-1,v.shape[1],3)
    use = d['use'].ravel()
    refill = 1-np.exp(-2.5/d['recovery'].ravel())
    pools = (1.,0.)
    logs = []
    for j in range(v.shape[1]):
        e,i,w = initial[:,j].T
        if j:
            w = .18*w+.82*state[2]
        state = (e,i,w)
        for k,u in enumerate(v[:,j].T):
            state,pools = _tick(state,pools,pars,u,use,refill)
            if record and k%2:
                logs.append(np.stack(state[:2],-1))
    if record:
        return np.log1p(np.stack(logs,2))
    return state[2],pools


