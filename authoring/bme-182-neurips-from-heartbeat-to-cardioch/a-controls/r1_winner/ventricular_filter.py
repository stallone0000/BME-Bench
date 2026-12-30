"""Beat-local likelihoods and Gaussian filtering for the calibrated phantom."""
import numpy as np

import phantom as p
from acquisition import _template


_STATE_SIZE = 31
_FIXTURE = slice(25, 28)
_CARRIER = slice(28, 31)
_STATE_IDENTITY = np.eye(_STATE_SIZE)
_E = np.einsum('ij,lk->lijk', np.eye(4), p.H).reshape(12, 4, 20)
_FAULT_MEAN = np.array([0., 0., -.20, -.20]) / p.SCALE[:4]
_FAULT_VAR = (np.array([5., 10., .29, .32]) / p.SCALE[:4])**2
_FREQ = 2 * np.pi * np.fft.rfftfreq(600)
_FILTER = np.exp(-.5 * (np.array([2.5, 6., 15.])[:, None] * _FREQ)**2)
_FILTER -= np.exp(-2 * (np.array([2.5, 6., 15.])[:, None] * _FREQ)**2)
_CLOCK = np.arange(600)
_GATE = np.stack([np.minimum(_CLOCK, 600 - _CLOCK) <= 60] * 2
                 + [(_CLOCK >= 70) & (_CLOCK < 340)])
_WINDOW = np.arange(-50, 51)
_BETA = np.array([21.001, 26.001, 48.001])
_PHASE_FREQ = np.pi / 50


def _electrical(prediction, value, variance, temperature=1.):
    """Marginalize the common contact-fault flag for each lead."""
    err = value - prediction
    good_var = variance * temperature
    bad_var = good_var + _FAULT_VAR
    fault_err = err - _FAULT_MEAN
    good = np.log(.775) - .5 * np.sum(np.log(good_var) + err**2 / good_var, axis=-1)
    bad = np.log(.225) - .5 * np.sum(np.log(bad_var) + fault_err**2 / bad_var, axis=-1)
    total = np.logaddexp(good, bad)
    pg = np.exp(good - total)[..., None]
    w = pg / good_var + (1 - pg) / bad_var
    score = pg * err / good_var + (1 - pg) * fault_err / bad_var
    return total.sum(axis=-1), w, score


def _phase(x, study, differentiate):
    """Evaluate the calibrated timing map and its derivative with respect to fields."""
    fields = p.fields(x)
    q, dq = _template((_CLOCK + 300) % 600 - 300 - fields[..., 0, None], 0)
    t, dt = _template(_CLOCK - study['tp'] - fields[..., 1, None], 1)
    aq = np.exp(fields[..., 2, None])
    at = np.exp(fields[..., 3, None])
    y = aq * q + at * t + .11 * np.exp(-.5 * ((_CLOCK - 512) / 12)**2)
    yc = y - y.mean(axis=-1, keepdims=True)
    std = np.sqrt(np.sum(yc**2, axis=-1, keepdims=True) / 599)
    z = yc / std
    filt = (_FILTER[:, None, :] * np.fft.rfft(z)[:, None])
    band = np.fft.irfft(filt, n=600) * _GATE[:, None]
    norm = np.sqrt(np.maximum(np.sum(band**2, axis=-1, keepdims=True), 1e-6))
    spectrum = np.fft.rfft(band)
    ref = spectrum[:, :, 1:2].conj()
    normalizer = norm * norm[:, :, 1:2] + 1e-6
    corr = np.fft.irfft(spectrum * ref, n=600)[..., _WINDOW] / normalizer
    prob = corr * _BETA[None, :, None, None]
    prob = np.exp(prob - prob.max(axis=-1, keepdims=True))
    prob /= prob.sum(axis=-1, keepdims=True)
    lag = np.sum(prob * _WINDOW, axis=-1)
    lag -= lag[:, :, 1:2].copy()
    lag = lag.swapaxes(1, 2)
    if not differentiate:
        return fields, lag, None

    dy = np.stack([aq * dq, at * dt, aq * q, at * t], axis=2)
    dy -= dy.mean(axis=-1, keepdims=True)
    dz = (dy - z[:, :, None] * (dy * z[:, :, None]).sum(axis=-1, keepdims=True) / 599) / std[:, :, None]
    dband = np.fft.irfft(_FILTER[:, None, None, :] * np.fft.rfft(dz)[:, None], n=600)
    dband *= _GATE[:, None, None]
    dnorm = (dband * band[..., None, :]).sum(axis=-1) / norm
    dnorm *= norm > .001
    dspectrum = np.fft.rfft(dband)
    own = np.fft.irfft(dspectrum * ref[..., None, :], n=600)[..., _WINDOW]
    other = np.fft.irfft(spectrum[..., None, :] * dspectrum[:, :, 1:2].conj(),
                        n=600)[..., _WINDOW]
    dc_own = (own - (dnorm * norm[:, :, 1:2])[..., None] * corr[..., None, :])
    dc_ref = (other - (norm * dnorm[:, :, 1:2])[..., None] * corr[..., None, :])
    dl_dc = (prob * (_WINDOW - np.sum(prob * _WINDOW, axis=-1, keepdims=True))
             * _BETA[None, :, None, None] / normalizer)
    d_own = (dc_own * dl_dc[..., None, :]).sum(axis=-1).transpose(0, 2, 1, 3)
    d_ref = (dc_ref * dl_dc[..., None, :]).sum(axis=-1).transpose(0, 2, 1, 3)
    dlag = (d_own[..., None] * p.H[None, :, None, None, :]
            + d_ref[..., None] * p.H[1]) * p.SCALE[None, None, None, :4, None]
    dlag[:, 1] = 0.
    return fields, lag, dlag.reshape(len(x), 12, 3, 20)


def _drive(x, study, differentiate):
    fields, lag, dlag = _phase(x, study, differentiate)
    angle = _PHASE_FREQ * lag
    sine, cosine = np.sin(angle), np.cos(angle)
    dep = .5 * (sine[..., 0] + sine[..., 1])
    drive = np.stack([.044 * dep + .015 * np.sin(2 * angle[..., 1]) + .002 * fields[..., 0],
                      .067 * sine[..., 2] + .024 * np.sin(2 * angle[..., 2]) + .0025 * fields[..., 1],
                      .35 * fields[..., 2] + .50 * fields[..., 3],
                      .10 * np.sin(2 * angle[..., 2]) - .12 * dep], axis=-1)
    if not differentiate:
        return drive, None
    ds = _PHASE_FREQ * cosine[..., None] * dlag
    ds2 = 2 * _PHASE_FREQ * np.cos(2 * angle)[..., None] * dlag
    ddep = .5 * (ds[..., 0, :] + ds[..., 1, :])
    df = _E * p.SCALE[None, :4, None]
    dense = np.stack([.044 * ddep + .015 * ds2[..., 1, :] + .002 * df[:, 0],
                      .067 * ds[..., 2, :] + .024 * ds2[..., 2, :] + .0025 * df[:, 1],
                      np.broadcast_to(.35 * df[:, 2] + .50 * df[:, 3], ddep.shape),
                      .10 * ds2[..., 2, :] - .12 * ddep], axis=-2)
    return drive, dense


class Tracks:
    def __init__(self, study):
        self.study = study
        v = study['vertex']
        self.spatial = p.W[v]
        self.reserve_basis = p.U[v]
        self.z = p.Z[v]
        self.az = p.AZ[v]
        self.radius = np.sqrt(1 - (1 - self.z)**2)
        self.rest = p.rest(study['radii'])[v]
        self.t = study['frame'] / 50.
        self.beam = study['beam']
        self.probe = 1.25 * self.beam
        self.span = study['span']
        self.tags = study['tags']
        self.noise = max(float(study['noise']), 1e-4)
        self.bias = max(float(study['bias']), 1e-5)
        self.offsets = np.repeat(np.eye(8), 8, axis=0)

    def predict(self, state, differentiate=True):
        x = state[:, :25].reshape(-1, 5, 5)
        drive, derivative = _drive(x, self.study, differentiate)
        early, late, power, shear = np.moveaxis(self.spatial @ drive, -1, 0)
        reserve = (self.reserve_basis @ x[:, 4, :, None])[..., 0]
        onset_tanh = np.tanh(early / .048)
        peak_tanh = np.tanh((late + .48 * early) / .124)
        end_tanh = np.tanh(late / .12)
        onset = .071 + .048 * onset_tanh
        peak = .373 + .124 * peak_tanh
        end = .82 + .09 * end_tanh
        rise = np.clip((self.t - onset) / (peak - onset), 0., 1.)
        fall = np.clip((self.t - peak) / (end - peak), 0., 1.)
        up = np.sin(.5 * np.pi * rise)**2
        down = np.cos(.5 * np.pi * fall)**2
        active = up * down
        strength = np.tanh(.74 * reserve + 2 * power)
        amplitude = active * (1 + .37 * strength)
        twist = np.tanh(5 * shear)
        turn = (.24 + .18 * twist) * (.57 - self.z)
        theta = self.az + amplitude * turn
        contraction = .26 - .065 * self.z
        radius = self.radius * (1 - amplitude * contraction)
        rx, ry, rz = self.study['radii']
        cs, sn = np.cos(theta), np.sin(theta)
        bx, by, bz = np.moveaxis(self.beam, -1, 0)
        pos = np.stack([rx * radius * cs, ry * radius * sn,
                        rz * self.z * (1 - .135 * amplitude)], axis=-1)
        ideal = np.sum((pos - self.rest) * self.beam, axis=-1)
        probe = (self.probe @ state[:, _FIXTURE, None])[..., 0]
        if not differentiate:
            return ideal + probe, None

        d_early, d_late, d_power, d_shear = np.moveaxis(
            np.einsum('bvl,blki->bvki', self.spatial, derivative, optimize=True), 2, 0)
        d_onset = (1 - onset_tanh**2)[..., None] * d_early
        d_peak = (1 - peak_tanh**2)[..., None] * (d_late + .48 * d_early)
        d_end = (.09 / .12 * (1 - end_tanh**2))[..., None] * d_late
        d_rise = ((rise - 1)[..., None] * d_onset - rise[..., None] * d_peak) / (peak - onset)[..., None]
        d_fall = ((fall - 1)[..., None] * d_peak - fall[..., None] * d_end) / (end - peak)[..., None]
        d_active = ((.5 * np.pi * np.sin(np.pi * rise) * down)[..., None] * d_rise
                    - (.5 * np.pi * np.sin(np.pi * fall) * up)[..., None] * d_fall)
        d_strength = .37 * active * (1 - strength**2)
        d_amplitude = (1 + .37 * strength)[..., None] * d_active + (2 * d_strength)[..., None] * d_power
        d_radius = -self.radius * contraction * (bx * rx * cs + by * ry * sn)
        d_theta = radius * (-bx * rx * sn + by * ry * cs)
        d_projection = d_radius + d_theta * turn - .135 * rz * self.z * bz
        electrical = (d_projection[..., None] * d_amplitude
                      + (.9 * d_theta * amplitude * (1 - twist**2) * (.57 - self.z))[..., None] * d_shear)
        reserve_jac = (.74 * d_projection * d_strength)[..., None] * self.reserve_basis
        jac = np.concatenate([electrical, reserve_jac, self.probe, np.zeros_like(self.probe)], axis=-1)
        return ideal + probe, jac

    def likelihood(self, prediction, noise=None):
        """Wrapped Gaussian mixture, summed over aliases near the observed tag."""
        if noise is None:
            noise = self.noise
        err = (self.tags - prediction + self.span) % (2 * self.span) - self.span
        variance = noise**2
        broad_var = variance + 3.8**2
        aliases = err[..., None] + (2 * self.span)[..., None] * np.arange(-2, 3)
        narrow_terms = .925 / np.sqrt(variance) * np.exp(-.5 * aliases**2 / variance)
        narrow = narrow_terms.sum(axis=-1)
        narrow_score = np.sum(narrow_terms * aliases, axis=-1) / variance
        # Evaluate the broad wrap by its Fourier series for tight spans.
        # For wider spans the nearest three aliases are sufficient.
        use_fourier = self.span < 4.
        freq = np.pi / self.span
        phase = freq * err
        coeff = np.exp(-.5 * broad_var * freq**2)
        broad_fourier = .075 * np.sqrt(2 * np.pi) / (2 * self.span)
        broad = broad_fourier * (1 + 2 * (coeff * np.cos(phase) + coeff**4 * np.cos(2 * phase)))
        broad_score = broad_fourier * 2 * freq * (coeff * np.sin(phase) + 2 * coeff**4 * np.sin(2 * phase))
        component = .075 / np.sqrt(broad_var) * np.exp(-.5 * aliases**2 / broad_var)
        broad = np.where(use_fourier, broad, component.sum(axis=-1))
        broad_score = np.where(use_fourier, broad_score, (component * aliases).sum(axis=-1) / broad_var)
        total = narrow + broad
        score = (narrow_score + broad_score) / total
        weight = (narrow / variance + np.where(use_fourier, 0., broad / broad_var)) / total
        return np.log(total), weight, score


def _prior(history, study):
    r, d, a = (study[key] for key in ('rhythm', 'drift', 'retention'))
    batch = len(r)
    init = int(study['tick']) == 0 or history is None
    if init:
        r, d, a = np.zeros_like(r), np.zeros_like(d), np.zeros_like(a)
    transition = np.zeros((batch, _STATE_SIZE, _STATE_SIZE))
    transition[:, :25, :25] = r[:, None, None] * np.eye(25)
    transition[:, _FIXTURE, _FIXTURE] = d[:, None, None] * np.eye(3)
    transition[:, _CARRIER, _CARRIER] = a[:, None, None] * np.eye(3)
    transition[:, _CARRIER, _FIXTURE] = ((1 - a) * d)[:, None, None] * np.eye(3)
    innovation = np.zeros_like(transition)
    innovation[:, :25, :25] = (1 - r**2)[:, None, None] * np.kron(study['cov'], np.eye(5))
    unit = (1 - d**2)[:, None, None] * np.eye(3)
    innovation[:, _FIXTURE, _FIXTURE] = unit
    innovation[:, _CARRIER, _FIXTURE] = (1 - a)[:, None, None] * unit
    innovation[:, _FIXTURE, _CARRIER] = innovation[:, _CARRIER, _FIXTURE]
    innovation[:, _CARRIER, _CARRIER] = (1 - a)[:, None, None]**2 * unit + .035**2 * np.eye(3)
    if init:
        return np.zeros((batch, _STATE_SIZE)), innovation, None
    previous, covariance, _ = history
    cross = covariance @ transition.swapaxes(-1, -2)
    return ((transition @ previous[..., None])[..., 0], transition @ cross + innovation, cross)


def _electrical_design(response):
    batch = len(response)
    matrix = np.zeros((batch, 12, 4, _STATE_SIZE))
    matrix[..., :20] = _E
    matrix[..., _CARRIER] = np.einsum('lki,bij->blkj', _E, response)
    return matrix


def _electrical_fit(matrix, value, variance, center, precision):
    state = center.copy()
    design = matrix.reshape(len(state), 48, _STATE_SIZE)
    trans = design.swapaxes(-1, -2)
    for temperature in (24., 12., 6., 3., 1.6, 1., 1., 1., 1., 1.):
        prediction = (matrix @ state[:, None, :, None])[..., 0]
        _, w, score = _electrical(prediction, value, variance, temperature)
        normal = trans @ (w.reshape(-1, 48, 1) * design) + precision
        step = np.linalg.solve(normal, trans @ score.reshape(-1, 48, 1)
                               - precision @ (state - center)[..., None])[..., 0]
        state += step
    return state, np.linalg.inv(normal)


def _probe_start(tracks, prediction, jacobian, state, covariance):
    # The initial search follows the electrical posterior correlations as it
    # varies the fixture. Refine each promising wrap assignment with both
    # reserve and track offsets free to move.
    search = slice(20, 28)
    reduced_cov = covariance[:, search, search]
    reduced_prec = np.linalg.inv(reduced_cov)
    conditional = covariance[:, :, search] @ reduced_prec
    projected = jacobian @ conditional
    u_cov = covariance[:, _FIXTURE, _FIXTURE]
    reserve_given_u = reduced_cov[:, :5, 5:] @ np.linalg.inv(u_cov)
    u_effect = projected[..., 5:] + projected[..., :5] @ reserve_given_u
    grid = np.linspace(-3., 3., 7)
    grid = np.stack(np.meshgrid(grid, grid, grid, indexing='ij'), -1).reshape(-1, 3)
    delta_u = grid @ np.linalg.cholesky(u_cov).swapaxes(-1, -2)
    pred = prediction[:, None] + delta_u @ u_effect.swapaxes(-1, -2)
    err = (tracks.tags[:, None] - pred + tracks.span[:, None]) % (2 * tracks.span[:, None]) - tracks.span[:, None]
    at_fixed_u = reduced_cov[:, :5, :5] - reserve_given_u @ reduced_cov[:, 5:, :5]
    var = (tracks.noise**2 + tracks.bias**2
           + .55 * np.sum((projected[..., :5] @ at_fixed_u) * projected[..., :5], axis=-1))
    var = var[:, None]
    point = .925 / np.sqrt(var) * np.exp(-.5 * err**2 / var)
    broad = .075 * np.sqrt(2 * np.pi) / (2 * tracks.span[:, None])
    scoring = np.log(point + broad).sum(axis=-1) - .5 * (grid**2).sum(axis=-1)
    k = 14
    best = np.argpartition(scoring, -k, axis=1)[:, -k:]
    delta_u = np.take_along_axis(delta_u, best[..., None], axis=1)
    delta_reserve = delta_u @ reserve_given_u.swapaxes(-1, -2)
    delta = np.concatenate([delta_reserve, delta_u, np.zeros((len(state), k, 8))], axis=-1)
    prec = np.zeros((len(state), 1, 16, 16))
    prec[:, 0, :8, :8] = reduced_prec
    prec[:, 0, 8:, 8:] = np.eye(8) / tracks.bias**2
    design = np.concatenate([projected, np.broadcast_to(tracks.offsets, (len(state), 64, 8))], axis=-1)
    design = design[:, None]
    dt = design.swapaxes(-1, -2)
    for i in range(12):
        pred = prediction[:, None] + (design @ delta[..., None])[..., 0]
        err = (tracks.tags[:, None] - pred + tracks.span[:, None]) % (2 * tracks.span[:, None]) - tracks.span[:, None]
        var = tracks.noise**2 * (3.2 if i < 3 else 1.65 if i < 6 else 1.)
        point = .925 / np.sqrt(var) * np.exp(-.5 * err**2 / var)
        denom = point + broad
        w = point / (var * denom)
        normal = dt @ (w[..., None] * design) + prec
        score = dt @ (w * err)[..., None] - prec @ delta[..., None]
        if i == 11:
            break
        delta += np.linalg.solve(normal, score)[..., 0]
    scoring = np.log(denom).sum(axis=-1) - .5 * np.sum(delta * (prec @ delta[..., None])[..., 0], axis=-1)
    chosen = delta[np.arange(len(state)), scoring.argmax(axis=1)]
    return state + (conditional @ chosen[:, :8, None])[..., 0], chosen[:, 8:]


def _joint_fit(tracks, design, value, variance, center, precision, state, offsets):
    batch = len(state)
    jac_e = np.pad(design.reshape(batch, 48, _STATE_SIZE), ((0, 0), (0, 0), (0, 8)))
    jt_e = jac_e.swapaxes(-1, -2)
    offset_design = np.broadcast_to(tracks.offsets, (batch, 64, 8))
    prec = np.zeros((batch, _STATE_SIZE + 8, _STATE_SIZE + 8))
    prec[:, :_STATE_SIZE, :_STATE_SIZE] = precision
    prec[:, _STATE_SIZE:, _STATE_SIZE:] = np.eye(8) / tracks.bias**2
    mean = np.pad(center, ((0, 0), (0, 8)))
    state = np.concatenate([state, offsets], axis=-1)
    for i in range(14):
        pred_m, jac_m = tracks.predict(state[:, :_STATE_SIZE])
        pred_m += (offset_design @ state[:, _STATE_SIZE:, None])[..., 0]
        jac_m = np.concatenate([jac_m, offset_design], axis=-1)
        jt_m = jac_m.swapaxes(-1, -2)
        pred_e = (design @ state[:, None, :_STATE_SIZE, None])[..., 0]
        noise = tracks.noise * (1.35 if i < 2 else 1.)
        lm, wm, sm = tracks.likelihood(pred_m, noise)
        le, we, se = _electrical(pred_e, value, variance)
        delta = state - mean
        normal = prec + jt_e @ (we.reshape(batch, 48, 1) * jac_e) + jt_m @ (wm[..., None] * jac_m)
        score = jt_e @ se.reshape(batch, 48, 1) + jt_m @ sm[..., None] - prec @ delta[..., None]
        step = np.linalg.solve(normal, score)[..., 0]
        if i >= 5 and np.max(np.abs(step)) < .003:
            break
        if i == 13:
            break
        # First test the step on the local model, with a bound on changes in
        # nonlinear phase and geometry during one iteration.
        length = np.minimum(1., .72 / np.maximum(.72, np.max(np.abs(step[:, :25]), axis=1)))
        delta_e = (design @ step[:, None, :_STATE_SIZE, None])[..., 0]
        delta_m = (jac_m @ step[..., None])[..., 0]
        cost = le + lm.sum(axis=1) - .5 * (delta * (prec @ delta[..., None])[..., 0]).sum(axis=-1)
        for _ in range(4):
            trial_delta = delta + length[:, None] * step
            cle, _, _ = _electrical(pred_e + length[:, None, None] * delta_e, value, variance)
            clm, _, _ = tracks.likelihood(pred_m + length[:, None] * delta_m, noise)
            trial_cost = (cle + clm.sum(axis=1)
                          - .5 * (trial_delta * (prec @ trial_delta[..., None])[..., 0]).sum(axis=-1))
            length = np.where(trial_cost >= cost - 1e-8, length, .5 * length)
        state += length[:, None] * step
    return state[:, :_STATE_SIZE], state[:, _STATE_SIZE:], pred_m, jac_m


def recover(encoder, location, uncertainty, study):
    previous = getattr(encoder, '_ventricular_history', None)
    center, covariance, cross = _prior(previous, study)
    precision = np.linalg.inv(covariance + 1e-10 * _STATE_IDENTITY)
    design = _electrical_design(study['response'])
    value = location / p.SCALE[:4]
    variance = (uncertainty / p.SCALE[:4])**2 + 1e-8
    state, conditional = _electrical_fit(design, value, variance, center, precision)
    tracks = Tracks(study)
    prediction, jacobian = tracks.predict(state)
    state, offsets = _probe_start(tracks, prediction, jacobian, state, conditional)
    state, offsets, prediction, jacobian = _joint_fit(
        tracks, design, value, variance, center, precision, state, offsets)
    local_mean, local_cov = _mechanical_prior(tracks, prediction, jacobian, state, offsets,
                                               center, precision)
    mode = state
    state, covariance = _contact_posterior(design, value, variance, local_mean, local_cov)
    changed = np.max(np.abs(state[:, :25] - mode[:, :25]), axis=-1) > .38
    if changed.any():
        subset = dict(study)
        for key in ('vertex', 'frame', 'beam', 'span', 'tags'):
            subset[key] = subset[key][changed]
        local_tracks = Tracks(subset)
        current = state[changed]
        local_offsets = offsets[changed].copy()
        local_prediction, local_jacobian = local_tracks.predict(current)
        for _ in range(5):
            pred = local_prediction + np.repeat(local_offsets, 8, axis=-1)
            _, weight, score = local_tracks.likelihood(pred)
            information = weight.reshape(-1, 8, 8).sum(axis=-1) + 1 / tracks.bias**2
            gradient = score.reshape(-1, 8, 8).sum(axis=-1) - local_offsets / tracks.bias**2
            local_offsets += gradient / information
        local_prediction += np.repeat(local_offsets, 8, axis=-1)
        offset_jacobian = np.broadcast_to(tracks.offsets, (len(current), 64, 8))
        local_jacobian = np.concatenate([local_jacobian, offset_jacobian], axis=-1)
        local_mean, local_cov = _mechanical_prior(local_tracks, local_prediction, local_jacobian,
                                                   current, local_offsets, center[changed], precision[changed])
        state[changed], covariance[changed] = _contact_posterior(
            design[changed], value[changed], variance[changed], local_mean, local_cov)
    correction = None
    if cross is not None:
        # Use the current beat's information about the preceding one to
        # balance waveform fidelity against fidelity of the beat change.
        old_mean, _, old_output = previous
        smooth = old_mean[:, :20] + (cross[:, :20] @ precision @ (state - center)[..., None])[..., 0]
        correction = .40 * np.clip(old_output[:, :4].reshape(-1, 20) - smooth, -.75, .75)
    output = _physical(encoder, _render_estimate(state, covariance, correction), study)
    encoder._ventricular_history = (state, covariance, output.copy())
    return output


def _render_estimate(state, covariance, correction):
    # Match posterior mean template amplitudes and contractile activation.
    # Filter history remains in coefficient space.
    x = state[:, :25].reshape(-1, 5, 5).copy()
    if correction is not None:
        x[:, :4] += correction.reshape(-1, 4, 5)
    for i in (2, 3):
        cov = covariance[:, 5 * i:5 * (i + 1), 5 * i:5 * (i + 1)]
        logvar = np.sum((p.H @ cov) * p.H, axis=-1) * p.SCALE[i]**2
        x[:, i] += (.5 * logvar / p.SCALE[i]) @ np.linalg.pinv(p.H).T

    angles = slice(0, p.N_AZ)
    territorial = p.W[angles] @ p.H
    reserve_design = .74 * p.U[angles]
    activation_design = np.concatenate([.70 * p.SCALE[2] * territorial,
                                        p.SCALE[3] * territorial, reserve_design], axis=-1)
    mean = state[:, 10:25] @ activation_design.T
    var = np.maximum(0., np.sum((activation_design @ covariance[:, 10:25, 10:25])
                                * activation_design, axis=-1))
    nodes, weights = np.polynomial.hermite.hermgauss(10)
    activation = np.tanh(mean[..., None] + np.sqrt(2 * var[..., None]) * nodes)
    target = np.arctanh(np.clip(activation @ (weights / np.sqrt(np.pi)), -.99999, .99999))
    level = x[:, 2] @ activation_design[:, :5].T + x[:, 3] @ activation_design[:, 5:10].T
    x[:, 4] = (target - level) @ np.linalg.pinv(reserve_design).T
    return x


def _physical(encoder, x, study):
    """Enforce limits on the mesh as well as on the spatial coefficients."""
    x = np.clip(x, -6., 6.)
    grid = np.arange(50 * len(p.Z))[None, :]
    for _ in range(14):
        _, phase = p.encode(encoder, p.voltage(p.fields(x), study))
        xyz = p.positions(x, phase, study['radii'], grid % len(p.Z), grid // len(p.Z))
        xyz = xyz.reshape(len(x), 50, 8, 24, 3)
        movement = ((xyz - xyz[:, :1])**2).sum(axis=-1).max(axis=(1, 2, 3))
        travel = ((xyz - np.roll(xyz, -1, axis=1))**2).sum(axis=-1).max(axis=(1, 2, 3))
        around = np.roll(xyz, -1, axis=3)[:, :, :-1] - xyz[:, :, :-1]
        along = xyz[:, :, 1:] - xyz[:, :, :-1]
        facets = np.cross(around, along)
        orientation = np.sum(facets * facets[:, :1], axis=-1).min(axis=(1, 2, 3))
        displacement_ok = (movement <= 23.9999**2) & (travel <= 3.4999**2)
        bad = ~(displacement_ok & (orientation > 0))
        if not bad.any():
            return x
        x[bad, 4, 0] = np.maximum(-6., x[bad, 4, 0] - .65)
        x[bad, 4, 1:] *= .8
        x[bad, :4] *= np.where(travel[bad, None, None] > 3.4999**2, .8, .97)
    x[bad] = 0.
    x[bad, 4, 0] = -6.
    return x


def _mechanical_prior(tracks, prediction, jacobian, state, offsets, center, precision):
    _, weight, score = tracks.likelihood(prediction)
    jac_t = jacobian.swapaxes(-1, -2)
    normal = jac_t @ (weight[..., None] * jacobian)
    normal[:, :_STATE_SIZE, :_STATE_SIZE] += precision
    normal[:, _STATE_SIZE:, _STATE_SIZE:] += np.eye(8) / tracks.bias**2
    gradient = (jac_t @ score[..., None])[..., 0]
    gradient[:, :_STATE_SIZE] -= (precision @ (state - center)[..., None])[..., 0]
    gradient[:, _STATE_SIZE:] -= offsets / tracks.bias**2
    inverse = np.linalg.inv(normal)
    local_center = state + (inverse[:, :_STATE_SIZE] @ gradient[..., None])[..., 0]
    return local_center, inverse[:, :_STATE_SIZE, :_STATE_SIZE]


def _contact_posterior(design, observation, variance, center, covariance):
    """Integrate fault assignments with a deterministic beam of Gaussian updates."""
    batch = len(center)
    max_components = 80
    # Distant leads establish the spatial field early. Process the least
    # well-observed sites last so they do not crowd out informative hypotheses.
    sequence = np.array([0, 8, 2, 11, 6, 3, 1, 4, 7, 9, 5, 10])
    quality = np.minimum(30., np.log(variance).mean(axis=-1))
    order = sequence[np.argsort(quality[:, sequence] > 0., axis=1, kind='stable')]
    rows = np.arange(batch)
    mean = center[:, None]
    cov = covariance[:, None]
    log_prob = np.zeros((batch, 1))
    for leads in order.T:
        mat = design[rows, leads][:, None]
        meas = observation[rows, leads][:, None]
        var = variance[rows, leads][:, None]
        projected = mat @ cov
        small = projected @ mat.swapaxes(-1, -2)
        noise = np.stack([var, var + _FAULT_VAR], axis=2)
        innovation = small[:, :, None] + noise[..., None, :] * np.eye(4)
        err = meas - (mat @ mean[..., None])[..., 0]
        err = np.stack([err, err - _FAULT_MEAN], axis=2)
        chol = np.linalg.cholesky(innovation)
        whitened = np.linalg.solve(chol, err[..., None])[..., 0]
        log_weight = (log_prob[..., None] + np.log([.775, .225])
                      - np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum(axis=-1)
                      - .5 * (whitened**2).sum(axis=-1))
        missing = np.all(var[:, 0] > 1e5, axis=-1)
        log_weight[missing, :, 0] -= np.log(.775)
        log_weight[missing, :, 1] = -np.inf
        flattened = log_weight.reshape(batch, -1)
        count = min(max_components, flattened.shape[1])
        keep = np.argsort(flattened, axis=-1, kind='stable')[:, -count:]
        prior = keep // 2
        fault = keep % 2
        row = rows[:, None]
        gain = np.linalg.solve(chol[row, prior, fault], projected[row, prior])
        mean = mean[row, prior] + (whitened[row, prior, fault][..., None, :] @ gain)[..., 0, :]
        cov = cov[row, prior] - gain.swapaxes(-1, -2) @ gain
        log_prob = flattened[row, keep]
        log_prob -= log_prob[:, -1:]
    weight = np.exp(log_prob)
    weight /= weight.sum(axis=-1, keepdims=True)
    average = np.sum(weight[..., None] * mean, axis=1)
    delta = mean - average[:, None]
    combined = np.sum(weight[..., None, None] * (cov + delta[..., None] * delta[..., None, :]), axis=1)
    return average, combined
