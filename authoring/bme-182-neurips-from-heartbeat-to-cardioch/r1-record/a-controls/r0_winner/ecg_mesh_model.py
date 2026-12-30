"""Calibrated ECG conditioning. Implement recover inside the encoder."""
import math
import torch
from torch import nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.max_level, self.n_leads = 3, 12
        self.ref_lead, self.tau_max = 1, 50
        self.register_buffer('beta_raw', torch.tensor([21., 26., 48.]))
        num_freq_bands, tau_max = 8, self.tau_max
        freqs = (2.0 ** torch.arange(num_freq_bands).float()) * math.pi / float(max(tau_max, 1))
        self.register_buffer('delay_freqs', freqs)                # (F,)

    def _delay_descriptor_wave_spec(self, wave_spec: torch.Tensor):
        B, flat, T = wave_spec.shape
        L = self.max_level
        C = self.n_leads
        if flat != (L + 1) * C:
            raise ValueError(
                f'wave_spec shape {wave_spec.shape} incompatible with '
                f'max_level={L}, n_leads={C}'
            )
        W = wave_spec.reshape(B, L + 1, C, T)
        W_det = W[:, :L].float()

        F_det = torch.fft.rfft(W_det, dim=-1)
        F_ref = F_det[:, :, self.ref_lead:self.ref_lead + 1, :]
        S = F_det * F_ref.conj()
        R = torch.fft.irfft(S, n=T, dim=-1)

        eps = 1e-6
        norm_c = W_det.pow(2).sum(-1, keepdim=True).clamp(min=eps).sqrt()
        norm_r = norm_c[:, :, self.ref_lead:self.ref_lead + 1, :]
        R = R / (norm_c * norm_r + eps)

        R_shift = torch.fft.fftshift(R, dim=-1)
        center = T // 2
        tau_max = min(self.tau_max, center - 1)
        s, e = center - tau_max, center + tau_max + 1
        Rw = R_shift[..., s:e]
        W_len = Rw.shape[-1]

        beta = (F.softplus(self.beta_raw) + 1e-3).view(1, L, 1, 1)
        Rb = Rw * beta
        logp = F.log_softmax(Rb, dim=-1)
        p = logp.exp()
        pos = torch.arange(
            -tau_max, tau_max + 1,
            device=wave_spec.device, dtype=wave_spec.dtype,
        ).view(1, 1, 1, W_len)
        tau = (p * pos).sum(-1)
        ent = -(p * logp).sum(-1)

        tau = tau.transpose(1, 2).contiguous()
        ent = ent.transpose(1, 2).contiguous()
        delta = tau - tau[:, self.ref_lead:self.ref_lead + 1, :]
        return delta, ent

    def _fourier_features(self, delta: torch.Tensor) -> torch.Tensor:
        """delta: (B, C, L) → (B, C, L, 2*F) sin/cos features."""
        phi = delta.unsqueeze(-1) * self.delay_freqs                # (B, C, L, F)
        return torch.cat([phi.sin(), phi.cos()], dim=-1)            # (B, C, L, 2F)

    def condition(self, clean, polarities):
        # Three phase-localized detail bands of the canonical beat.
        z = (clean - clean.mean(-1, keepdim=True)) / (clean.std(-1, keepdim=True) + 1e-8)
        z = z * polarities[..., None]
        t = torch.arange(600)
        q = torch.minimum(t, 600 - t) <= 60
        rep = (t >= 70) & (t < 340)
        bands = []
        for scale, gate in zip((2.5, 6., 15.), (q, q, rep)):
            w = 2 * math.pi * torch.fft.rfftfreq(600) * scale
            filt = torch.exp(-.5*w.square()) - torch.exp(-2*w.square())
            bands.append(torch.fft.irfft(torch.fft.rfft(z) * filt) * gate)
        spec = torch.cat([*bands, z], 1)
        lag, _ = self._delay_descriptor_wave_spec(spec)
        return lag, self._fourier_features(lag)

    def recover(self, location, uncertainty, study):
        """Return the five spatial fields as (beats, 5, 5) coefficients."""
        with threadpool_limits(limits=1, user_api='blas'):
            return _recover(self, location, uncertainty, study)


import numpy as np
from scipy import fft
from threadpoolctl import threadpool_limits

import phantom
from acquisition import _template


_FIELD_JAC = np.einsum('lj,k,kh->lkhj', phantom.H, phantom.SCALE[:4],
                       np.eye(4)).reshape(12, 4, 20)
_TIME = np.arange(600)
_FREQUENCY = 2 * np.pi * fft.rfftfreq(600)
_LAGS = np.arange(-50, 51)
_FILTERS = [
    np.exp(-.5 * (scale * _FREQUENCY)**2) - np.exp(-2 * (scale * _FREQUENCY)**2)
    for scale in (2.5, 6., 15.)
]
_GATES = [np.minimum(_TIME, 600 - _TIME) <= 60] * 2 + [(_TIME >= 70) & (_TIME < 340)]


def _lag_jacobian(model, fields, study):
    """Differentiate the three normalized circular correlations."""
    q, t, gq, gt = np.moveaxis(fields, -1, 0)[..., None]
    q_wave, q_slope = _template((_TIME + 300) % 600 - 300 - q, 0)
    t_wave, t_slope = _template(_TIME - study['tp'] - t, 1)
    aq, at = np.exp(gq), np.exp(gt)
    q_wave, t_wave = aq * q_wave, at * t_wave
    voltage = q_wave + t_wave + .11 * np.exp(-.5 * ((_TIME - 512) / 12.)**2)
    voltage -= voltage.mean(axis=-1, keepdims=True)
    std = voltage.std(axis=-1, keepdims=True, ddof=1)
    z = voltage / (std + 1e-8)
    dz = np.stack((aq * q_slope, at * t_slope, q_wave, t_wave), axis=-2)
    dstd = (z[..., None, :] * dz).sum(axis=-1, keepdims=True) / 599.
    dz = (dz - dz.mean(axis=-1, keepdims=True) - z[..., None, :] * dstd)
    dz /= (std + 1e-8)[..., None, :]
    spectrum = fft.rfft(np.concatenate((z[..., None, :], dz), axis=-2).astype(np.float32))
    gradients = []
    beta = np.logaddexp(0., model.beta_raw.detach().numpy()) + .001
    for filt, gate, sharpness in zip(_FILTERS, _GATES, beta):
        band = fft.irfft(spectrum * filt.astype(np.float32)) * gate
        freq = fft.rfft(band)
        value, diff = freq[:, :, 0], freq[:, :, 1:]
        ref = value[:, 1:2]
        numerator = fft.irfft(value * ref.conj())[..., _LAGS]
        raw = band[:, :, 0]
        norm = np.sqrt(np.maximum((raw**2).sum(axis=-1), 1e-6))
        norm_ref = norm[:, 1:2]
        denom = norm * norm_ref + 1e-6
        corr = numerator / denom[..., None]
        logp = sharpness * corr
        prob = np.exp(logp - logp.max(axis=-1, keepdims=True))
        prob /= prob.sum(axis=-1, keepdims=True)
        lag = prob @ _LAGS
        weight = (sharpness * prob * (_LAGS - lag[..., None])).astype(np.float32)
        # The two terms distinguish perturbing the measured lead from
        # perturbing the II reference of every lead.
        dlocal = fft.irfft(diff * ref[..., None, :].conj())[..., _LAGS]
        dref = fft.irfft(value[..., None, :] * diff[:, 1:2].conj())[..., _LAGS]
        dnorm = (raw[..., None, :] * band[:, :, 1:]).sum(axis=-1) / norm[..., None]
        norm_weight = (weight * corr).sum(axis=-1)
        local = ((dlocal * weight[..., None, :]).sum(axis=-1)
                 - norm_weight[..., None] * dnorm * norm_ref[..., None]) / denom[..., None]
        reference = ((dref * weight[..., None, :]).sum(axis=-1)
                     - norm_weight[..., None] * dnorm[:, 1:2] * norm[..., None]) / denom[..., None]
        jac = np.einsum('blk,lki->bli', local, _FIELD_JAC)
        jac += reference @ _FIELD_JAC[1]
        gradients.append(jac - jac[:, 1:2])
    return np.stack(gradients, axis=-2)


def _track_jacobian(signal, reserve, radii, vertex, frame, beam):
    """Differentiate projected motion in the five local inputs."""
    early, late, power, shear = np.moveaxis(signal, -1, 0)
    onset_shape = np.tanh(early / .048)
    peak_shape = np.tanh((late + .48 * early) / .124)
    end_shape = np.tanh(late / .12)
    onset = .071 + .048 * onset_shape
    peak = .373 + .124 * peak_shape
    end = .82 + .09 * end_shape
    t = frame / 50.
    rise = np.clip((t - onset) / (peak - onset), 0., 1.)
    fall = np.clip((t - peak) / (end - peak), 0., 1.)
    up = np.sin(.5 * np.pi * rise)**2
    down = np.cos(.5 * np.pi * fall)**2
    active = up * down
    strength = np.tanh(.74 * reserve + 2 * power)
    a = active * (1 + .37 * strength)
    z = phantom.Z[vertex]
    twist = np.tanh(shear * 5)
    winding = (.24 + .18 * twist) * (.57 - z)
    theta = phantom.AZ[vertex] + a * winding
    r0 = np.sqrt(1 - (1 - z)**2)
    thinning = .26 - .065 * z
    r = r0 * (1 - a * thinning)
    rx, ry, rz = np.moveaxis(beam * radii, -1, 0)
    radial = rx * np.cos(theta) + ry * np.sin(theta)
    angular = r * (-rx * np.sin(theta) + ry * np.cos(theta))

    motion_slope = -r0 * thinning * radial + angular * winding - .135 * rz * z
    rise_slope = .5 * np.pi * np.sin(np.pi * rise) * down / (peak - onset)
    fall_slope = -.5 * np.pi * np.sin(np.pi * fall) * up / (end - peak)
    onset_slope = rise_slope * (rise - 1) * (1 - onset_shape**2)
    peak_slope = (-rise_slope * rise + fall_slope * (fall - 1)) * (1 - peak_shape**2)
    end_slope = -fall_slope * fall * .75 * (1 - end_shape**2)
    time_slope = motion_slope * (1 + .37 * strength)
    force_slope = motion_slope * active * .37 * (1 - strength**2)
    shear_slope = angular * a * .9 * (1 - twist**2) * (.57 - z)
    return np.stack((time_slope * (onset_slope + .48 * peak_slope),
                     time_slope * (peak_slope + end_slope),
                     2 * force_slope, shear_slope, .74 * force_slope), axis=-1)


def _tracks(model, x, fields, study):
    lag, phase = phantom.encode(model, phantom.voltage(fields, study))
    predicted = phantom.tracks(x, phase, study)
    signal = phantom.drive(x, phase)
    jac = _lag_jacobian(model, fields, study)
    w1, w2 = model.delay_freqs[:2].detach().numpy()
    c1 = w1 * np.cos(lag * w1)
    c2 = w2 * np.cos(lag * w2)
    dep_jac = .5 * (c1[..., 0, None] * jac[..., 0, :] + c1[..., 1, None] * jac[..., 1, :])
    signal_jac = np.stack((
        .044 * dep_jac + .015 * c2[..., 1, None] * jac[..., 1, :] + .002 * _FIELD_JAC[:, 0],
        (.067 * c1[..., 2, None] + .024 * c2[..., 2, None]) * jac[..., 2, :] + .0025 * _FIELD_JAC[:, 1],
        np.broadcast_to(.35 * _FIELD_JAC[:, 2] + .50 * _FIELD_JAC[:, 3], dep_jac.shape),
        .10 * c2[..., 2, None] * jac[..., 2, :] - .12 * dep_jac,
    ), axis=-2)
    vertex = study['vertex']
    mixing = phantom.W[vertex]
    reserve_basis = phantom.U[vertex]
    reserve = (reserve_basis * x[:, None, 4]).sum(axis=-1)
    local_jac = _track_jacobian(mixing @ signal, reserve, study['radii'], vertex,
                                study['frame'], study['beam'])
    mixed_jac = (mixing @ signal_jac.reshape(len(x), 12, 80)).reshape(*vertex.shape, 4, 20)
    electrical = (local_jac[..., :4, None] * mixed_jac).sum(axis=-2)
    return predicted, np.concatenate((electrical, local_jac[..., 4, None] * reserve_basis), axis=-1)


class _BeatPrior:
    def __init__(self, study):
        rho = study['rho']
        values, vectors = np.linalg.eigh(study['cov'])
        inverse = (vectors / np.maximum(values, 1e-9)) @ vectors.T
        precision = np.kron(inverse, np.eye(5))
        innovation = 1. / np.maximum(1. - rho**2, 1e-9)
        diagonal = np.r_[1., innovation] + np.r_[rho**2 * innovation, 0.]
        self.diagonal = diagonal[:, None, None] * precision
        self.off = (-rho * innovation)[:, None, None] * precision


_BAD_POINTS = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(float)
_BAD_COUNT = _BAD_POINTS.sum(axis=1)


def _mechanical_terms(residual, jac, noise, bias, outlier_fraction):
    """Marginalize the offset and the point-error indicators of each track."""
    residual = residual.reshape(-1, 8)
    good_var = noise**2
    bad_var = good_var + 3.8**2
    variance = good_var + _BAD_POINTS * (bad_var - good_var)
    weight = 1 / variance
    total_weight = weight.sum(axis=-1)
    offset_factor = bias**2 / (1 + bias**2 * total_weight)
    offset_evidence = residual @ weight.T
    loss = residual**2 @ weight.T - offset_evidence**2 * offset_factor
    logdet = np.log(variance).sum(axis=-1) + np.log1p(bias**2 * total_weight)
    logs = -.5 * (loss + logdet)
    logs += _BAD_COUNT * np.log(outlier_fraction / (1 - outlier_fraction))
    prob = np.exp(logs - logs.max(axis=-1, keepdims=True))
    prob /= prob.sum(axis=-1, keepdims=True)
    outer = (weight[..., None] * weight[:, None, :]) * offset_factor[:, None, None]
    precision = -(prob @ outer.reshape(256, 64)).reshape(-1, 8, 8)
    i = np.arange(8)
    precision[:, i, i] += prob @ weight
    jac = jac.reshape(-1, 8, 25)
    jt = jac.transpose(0, 2, 1) @ precision
    h = (jt @ jac).reshape(-1, 8, 25, 25).sum(axis=1)
    g = (jt @ residual[..., None]).reshape(-1, 8, 25).sum(axis=1)
    count = (prob @ _BAD_COUNT).sum()
    fraction = float(np.clip((2. + count) / (20. + residual.size), .015, .4))
    return g, h, fraction


def _physical_beats(model, x, study):
    _, _, _, xyz = phantom.render(model, x, study)
    travel = np.max(np.sum((xyz - xyz[:, :1])**2, axis=-1), axis=(1, 2))
    step = np.max(np.sum((np.roll(xyz, -1, axis=1) - xyz)**2, axis=-1), axis=(1, 2))
    mesh = xyz.reshape(len(x), 50, phantom.N_RING, phantom.N_AZ, 3)
    facet = mesh[:, :, :-1]
    normal = np.cross(np.roll(facet, -1, axis=3) - facet, mesh[:, :, 1:] - facet)
    oriented = np.min((normal * normal[:, :1]).sum(axis=-1), axis=(1, 2, 3))
    return (travel <= 24.**2) & (step <= 3.5**2) & (oriented > 0)


def _bounded_motion(model, x, study):
    x = x.clip(-6., 6.)
    affected = ~_physical_beats(model, x, study)
    if not affected.any():
        return x

    # Find the closest feasible point along the segment to a reference beat.
    beats = x[affected]
    reference = np.zeros_like(beats)
    neutral_safe = _physical_beats(model, reference, study)
    reference[~neutral_safe, 4, 0] = -6.
    delta = beats - reference
    good = np.zeros(len(beats))
    bad = np.ones(len(beats))
    for _ in range(13):
        scale = .5 * (good + bad)
        feasible = _physical_beats(model, reference + delta * scale[:, None, None], study)
        good = np.where(feasible, scale, good)
        bad = np.where(feasible, bad, scale)
    x[affected] = reference + delta * good[:, None, None]
    return x


_CONTACT_DESIGN = _FIELD_JAC / phantom.SCALE[None, :4, None]
_CONTACT_MEAN = np.array([0., 0., -.20, -.20]) / phantom.SCALE[:4]
_CONTACT_VAR = (np.array([5., 10., .29, .32]) / phantom.SCALE[:4])**2
_CONTACT_SIZES = np.arange(4)


def _gaussian_marginals(prior, h, g):
    """Block Gaussian elimination followed by marginal covariance recovery."""
    block = prior.diagonal + h
    rhs = g.copy()
    inv = np.empty_like(block)
    coupling = np.empty_like(prior.off)
    for i in range(len(block)):
        inv[i] = np.linalg.inv(block[i])
        if i + 1 < len(block):
            coupling[i] = prior.off[i] @ inv[i]
            block[i + 1] -= coupling[i] @ prior.off[i].T
            rhs[i + 1] -= coupling[i] @ rhs[i]
    state = (inv @ rhs[..., None])[..., 0]
    for i in range(len(block) - 2, -1, -1):
        state[i] -= coupling[i].T @ state[i + 1]
        inv[i] += coupling[i].T @ inv[i + 1] @ coupling[i]
    return state, inv


class _BeatContacts:
    """Joint contact inference within one beat, retaining competing fault patterns."""
    def __init__(self, location, variance):
        location = location / phantom.SCALE[:4]
        variance = variance / phantom.SCALE[:4]**2
        self.fraction = .19
        precision = 1 / (variance + _CONTACT_VAR)
        design = _CONTACT_DESIGN.reshape(48, 20)
        self.information = design.T @ (precision.reshape(-1, 48, 1) * design)
        self.natural = (precision * (location - self.fraction * _CONTACT_MEAN)).reshape(-1, 48) @ design
        order = np.argsort(np.mean(np.log1p(variance / _CONTACT_VAR), axis=-1), axis=-1)
        index = np.arange(len(order))[:, None]
        self.design = _CONTACT_DESIGN[order]
        self.location = location[index, order]
        self.variance = variance[index, order]
        self.informative = np.any(self.variance < 10 * _CONTACT_VAR, axis=-1)

    def gaussian_terms(self):
        return (np.pad(self.information, ((0, 0), (0, 5), (0, 5))),
                np.pad(self.natural, ((0, 0), (0, 5))))

    def _mixture(self, origin, covariance, width):
        n = len(origin)
        rows = np.arange(n)[:, None]
        mean = origin[:, None]
        cov = covariance[:, None]
        logs = np.zeros((n, 1))
        counts = np.zeros((n, 1))
        log_prior = np.log([1 - self.fraction, self.fraction])
        for j in range(12):
            design = self.design[:, j, None]
            cross = cov @ design.swapaxes(-1, -2)
            innovation = design @ cross
            sy = np.repeat(innovation[:, :, None], 2, axis=2)
            sy[:, :, 0][..., _CONTACT_SIZES, _CONTACT_SIZES] += self.variance[:, j, None]
            sy[:, :, 1][..., _CONTACT_SIZES, _CONTACT_SIZES] += self.variance[:, j, None] + _CONTACT_VAR
            residual = self.location[:, j, None] - (design @ mean[..., None])[..., 0]
            residual = np.stack((residual, residual - _CONTACT_MEAN), axis=2)
            cov_inv = np.linalg.inv(sy)
            delta = cov_inv @ residual[..., None]
            cost = (residual[..., None, :] @ delta)[..., 0, 0]
            logs = logs[..., None] + log_prior - .5 * (np.linalg.slogdet(sy)[1] + cost)
            flat = logs.reshape(n, -1)
            if flat.shape[1] > width:
                keep = np.argpartition(flat, -width, axis=1)[:, -width:]
            else:
                keep = np.broadcast_to(np.arange(flat.shape[1]), flat.shape)
            parent, fault = keep // 2, keep % 2
            cross = cross[rows, parent]
            weighted = cross @ cov_inv[rows, parent, fault]
            cov = cov[rows, parent] - weighted @ cross.swapaxes(-1, -2)
            mean = mean[rows, parent] + (cross @ delta[rows, parent, fault])[..., 0]
            logs = flat[rows, keep]
            counts = counts[rows, parent] + self.informative[:, j, None] * fault
        prob = np.exp(logs - logs.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
        correction = mean - origin[:, None]
        m = (prob[..., None] * correction).sum(axis=1)
        scatter = correction - m[:, None]
        v = (prob[..., None, None] * (cov + scatter[..., :, None] * scatter[..., None, :])).sum(axis=1)
        n_fault = (prob * counts).sum()
        fraction = (2. + n_fault) / (10. + self.informative.sum())
        self.fraction += .5 * (float(np.clip(fraction, .04, .65)) - self.fraction)
        return m, v

    def update(self, state, cov, damping, width):
        # Divide out the previous contact approximation before reintroducing
        # its fault mixture against the temporal and mechanical information.
        posterior_precision = np.linalg.inv(cov[:, :20, :20])
        cavity_precision = posterior_precision - self.information
        cavity_precision = .5 * (cavity_precision + cavity_precision.swapaxes(-1, -2))
        cavity_cov = np.linalg.inv(cavity_precision)
        cavity_natural = (posterior_precision @ state[:, :20, None])[..., 0] - self.natural
        origin = (cavity_cov @ cavity_natural[..., None])[..., 0]
        m, v = self._mixture(origin, cavity_cov, width)
        # Keep the Gaussian message stable when separated modes make the
        # mixture broader than its incoming distribution in some directions.
        candidate = np.linalg.inv(v) - cavity_precision
        candidate = .5 * (candidate + candidate.swapaxes(-1, -2))
        eigenvalue, rotation = np.linalg.eigh(candidate)
        candidate = (rotation * np.maximum(eigenvalue, 0.)[..., None, :]) @ rotation.swapaxes(-1, -2)
        target = (candidate @ (origin + m)[..., None] + cavity_precision @ m[..., None])[..., 0]
        self.information += damping * (candidate - self.information)
        self.natural += damping * (target - self.natural)


def _recover(model, location, uncertainty, study):
    n = len(location)
    prior = _BeatPrior(study)
    variance = np.maximum(uncertainty, np.array([.025, .08, .004, .005]))**2
    contacts = _BeatContacts(location, variance)
    for _ in range(11):
        h, g = contacts.gaussian_terms()
        state, covariance = _gaussian_marginals(prior, h, g)
        contacts.update(state, covariance, .6, 32)

    outlier_fraction = .10
    noise = max(float(study['noise']), 1e-6)
    bias = float(study['bias'])
    for i in range(15):
        x = state.reshape(n, 5, 5)
        fields = phantom.fields(x)[..., :4]
        pred, jac = _tracks(model, x, fields, study)
        # Delay sharp point-error assignments until the motion fit is close.
        extra_noise = max(0., .6 - .15 * i)
        mg, mh, outlier_fraction = _mechanical_terms(
            study['tags'] - pred, jac, np.hypot(noise, extra_noise), bias, outlier_fraction,
        )
        h, g = contacts.gaussian_terms()
        track_natural = mg + (mh @ state[..., None])[..., 0]
        state_new, covariance = _gaussian_marginals(prior, mh + h, track_natural + g)
        if i < 10:
            contacts.update(state_new, covariance, .55, 32)
        step = state_new - state
        step /= np.maximum(1., np.max(abs(step), axis=-1, keepdims=True) / .9)
        state += step
        if i >= 8 and np.max(abs(step)) < .004:
            break
    return _bounded_motion(model, state.reshape(n, 5, 5), study)
