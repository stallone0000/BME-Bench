#!/bin/bash
set -eu
# step 10
python3 - <<'PY'
from pathlib import Path
path=Path('EEG_forward_model.py')
head=path.read_bytes().split(b'    # EDIT BELOW\n')[0]+b'    # EDIT BELOW\n'
path.write_bytes(head+b'''    def condition(self, volume, noise):
        # The rows of P map voltages to the active part of the inverse volume.
        # Solve on that range, allowing for any unobservable sensor modes.
        th_threads = torch.get_num_threads()
        if th_threads > 2:
            torch.set_num_threads(2)
        inverse = self.forward_matrices[0]["P"].flatten(1).numpy()
        inverse_image = self.volume_to_vector(volume).flatten(1).numpy()
        with threadpool_limits(limits=2):
            left, singular, right = np.linalg.svd(inverse, full_matrices=False)
            keep = singular > singular[0] * 1e-12
            voltage = ((inverse_image @ right[keep].T) / singular[keep]) @ left[:, keep].T
        return voltage, np.asarray(noise, dtype=np.float64)


from threadpoolctl import threadpool_limits
''')
PY
python3 - <<'PY'
from pathlib import Path
p=Path('unet.py')
p.write_bytes(p.read_bytes().split(b'    # EDIT BELOW\n')[0]+b'    # EDIT BELOW\n')
PY
cat >> unet.py <<'PY'
    def forward(self, model, features):
        voltage, noise = features
        with threadpool_limits(limits=2):
            currents = reconstruct(model, voltage, noise)
        return model.vector_to_volume(th.from_numpy(currents))


import numpy as np
from scipy.special import ndtr
from threadpoolctl import threadpool_limits


def source_dictionary(model):
    xyz = model.xyz
    distance2 = np.sum((xyz[:, None] - xyz[None, :]) ** 2, axis=-1)
    widths = np.linspace(10, 30, 17)
    profiles = np.exp(-distance2[None] / (2 * widths[:, None, None] ** 2))
    profiles /= np.linalg.norm(profiles, axis=-1, keepdims=True)
    profiles = profiles.reshape(-1, len(xyz))
    fields = model.fields.transpose(2, 0, 1, 3).reshape(len(xyz), -1)
    fields = (profiles @ fields).reshape(len(profiles), 2, -1, 3)
    return profiles, fields


def normal_solve(gram, rhs):
    # Explicit symmetric 3x3 factorization also handles the large scan in
    # single precision. The small diagonal ridge protects degenerate leads.
    ridge = 2e-7 * (gram[..., 0] + gram[..., 3] + gram[..., 5]) + 1e-30
    a = np.sqrt(gram[..., 0] + ridge)
    b = gram[..., 1] / a
    c = gram[..., 2] / a
    d = np.sqrt(np.maximum(gram[..., 3] + ridge - b * b, ridge))
    e = (gram[..., 4] - b * c) / d
    f = np.sqrt(np.maximum(gram[..., 5] + ridge - c * c - e * e, ridge))
    u = rhs[..., 0] / a
    v = (rhs[..., 1] - b * u) / d
    w = (rhs[..., 2] - c * u - e * v) / f
    z = w / f
    y = (v - e * z) / d
    x = (u - b * y - c * z) / a
    return np.stack((x, y, z), axis=-1), a * d * f


def scan(lead, voltage, weights, count):
    lead = lead.astype(np.float32)
    n_templates, n_sensors, _ = lead.shape
    design = lead.transpose(1, 0, 2).reshape(n_sensors, -1)
    i, j = np.triu_indices(3)
    products = (lead[..., i] * lead[..., j]).transpose(1, 0, 2)
    products = np.ascontiguousarray(products.reshape(n_sensors, -1))
    scale = weights.mean(axis=1, keepdims=True)
    weights = np.ascontiguousarray(weights / scale, dtype=np.float32)
    result = []
    for start in range(0, len(voltage), 64):
        block = slice(start, start + 64)
        rhs = (((voltage[block] * weights[block]).astype(np.float32)) @ design)
        rhs = rhs.reshape(-1, n_templates, 3)
        gram = (weights[block] @ products).reshape(-1, n_templates, 6)
        moment, _ = normal_solve(gram, rhs)
        norm = np.linalg.norm(moment, axis=-1)
        # Favor plausible amplitudes without rejecting candidates whose
        # first fit is distorted by contact transients or gain errors.
        shrink = np.minimum(1.0, 2.0 / np.maximum(norm, 1e-12))
        score = np.sum(moment * rhs, axis=-1) * (shrink * (2 - shrink))
        score -= 1.5 * (np.maximum(0.48 - norm, 0) / 0.12) ** 2 / scale[block]
        result.append(np.argpartition(score, -count, axis=1)[:, -count:])
    return np.concatenate(result)


def contamination(residual, noise, broad, fraction):
    narrow_term = -0.5 * (residual / noise) ** 2 + np.log1p(-fraction)
    broad_term = -0.5 * (residual / broad) ** 2 + np.log(fraction * noise / broad)
    likelihood = np.logaddexp(narrow_term, broad_term)
    inlier = np.exp(narrow_term - likelihood)
    precision = inlier / noise**2 + (1 - inlier) / broad**2
    return likelihood, precision, inlier


def fit_candidates(lead, candidates, voltage, noise, broad, fraction, steps,
                   initial_weights):
    i, j = np.triu_indices(3)
    results = []
    for start in range(0, len(voltage), 24):
        block = slice(start, start + 24)
        design = lead[candidates[block]]
        a = design.transpose(0, 1, 3, 2)
        products = (design[..., i] * design[..., j]).transpose(0, 1, 3, 2)
        y = voltage[block, None]
        s = noise[block, None]
        t = broad[block, None]
        weights = np.broadcast_to(initial_weights[block, None], design.shape[:-1])
        for _ in range(steps):
            gram = np.einsum("bkcm,bkm->bkc", products, weights)
            rhs = np.einsum("bkcm,bkm->bkc", a, weights * y)
            moment, det = normal_solve(gram, rhs)
            norm = np.linalg.norm(moment, axis=-1)
            # Guard against rank-deficient fits and use the known upper range
            # to keep the robust iteration in the physical part of the model.
            moment *= np.minimum(1.0, 1.75 / np.maximum(norm, 1e-12))[..., None]
            residual = y - np.einsum("bkmc,bkc->bkm", design, moment)
            likelihood, weights, inlier = contamination(residual, s, t, fraction)
        norm = np.linalg.norm(moment, axis=-1)
        unit = moment / np.maximum(norm[..., None], 1e-12)
        fisher = np.einsum("bkmi,bkm,bkmj->bkij", design, weights, design)
        ridge = np.trace(fisher, axis1=-2, axis2=-1) * 2e-7 + 1e-30
        fisher += ridge[..., None, None] * np.eye(3)
        radial_variance = np.sum(unit * np.linalg.solve(fisher, unit[..., None])[..., 0],
                                 axis=-1)
        radial_sd = np.maximum(np.sqrt(np.maximum(radial_variance, 0)), 1e-7)
        low = (0.6 - norm) / radial_sd
        high = (1.6 - norm) / radial_sd
        mass = np.where(low > 0, ndtr(-low) - ndtr(-high), ndtr(high) - ndtr(low))
        mass = np.maximum(mass, 1e-100)
        log_evidence = (likelihood.sum(axis=-1) - np.log(det)
                        - 2 * np.log(np.maximum(norm, 0.5)) + np.log(mass))
        shift = (np.exp(-0.5 * low**2) - np.exp(-0.5 * high**2)) / (np.sqrt(2 * np.pi) * mass)
        posterior_norm = np.clip(norm + radial_sd * shift, 0.6, 1.6)
        results.append((log_evidence, moment, unit * posterior_norm[..., None], weights, inlier))
    return tuple(np.concatenate(parts) for parts in zip(*results))


def merge_candidates(new, old, size):
    if old is None:
        return new
    # Keep the old robust fits and add fresh minima of the quadratic search.
    combined = np.concatenate([old, new], axis=1)
    result = np.empty((len(new), size), dtype=np.intp)
    for row, indices in enumerate(combined):
        first = np.unique(indices, return_index=True)[1]
        result[row] = indices[np.sort(first)[:size]]
    return result


def calibrate(fields, ids, moments, weights, voltage, gain, mix, n_sites):
    n_sensors = len(gain)
    nominal = fields[ids, 0]
    delta = fields[ids, 1] - nominal
    lead = nominal + mix * delta
    clean = np.einsum("bmc,bc->bm", lead, moments)
    delta_voltage = np.einsum("bmc,bc->bm", delta, moments) * gain
    residual = voltage - gain * clean

    # Profile out the event's three moment components and its local width
    # variation before estimating the session-wide parameters.
    lower = np.maximum(ids - n_sites, ids % n_sites)
    upper = np.minimum(ids + n_sites, len(fields) - n_sites + ids % n_sites)
    derivative = fields[upper] - fields[lower]
    width = np.einsum("bmc,bc->bm",
                      derivative[:, 0] + mix * (derivative[:, 1] - derivative[:, 0]),
                      moments)
    nuisance = np.concatenate((lead, width[..., None]), axis=-1) * gain[None, :, None]
    weighted = nuisance * weights[..., None]
    local = nuisance.transpose(0, 2, 1) @ weighted
    ridge = np.diagonal(local, axis1=1, axis2=2).copy() * 1e-6 + 1e-10
    # One width step in this derivative spans two dictionary intervals.
    ridge[:, -1] += 0.18
    local += ridge[:, None, :] * np.eye(4)
    cross = np.concatenate((weighted.transpose(0, 2, 1) * clean[:, None],
                            weighted.transpose(0, 2, 1) @ delta_voltage[..., None]), axis=-1)
    nuisance_gradient = np.einsum("bmi,bm->bi", weighted, residual)
    solved = np.linalg.solve(local, cross)
    flat_cross = cross.reshape(-1, n_sensors + 1)
    matrix = np.zeros((n_sensors + 1, n_sensors + 1))
    matrix[np.arange(n_sensors), np.arange(n_sensors)] = np.sum(weights * clean**2, axis=0)
    matrix[:-1, -1] = matrix[-1, :-1] = np.sum(weights * clean * delta_voltage, axis=0)
    matrix[-1, -1] = np.sum(weights * delta_voltage**2)
    matrix -= flat_cross.T @ solved.reshape(-1, n_sensors + 1)
    gradient = np.r_[np.sum(weights * clean * residual, axis=0),
                     np.sum(weights * delta_voltage * residual)]
    gradient -= solved.reshape(-1, n_sensors + 1).T @ nuisance_gradient.ravel()

    # Fix the global amplitude gauge by constraining the mean gain to one.
    diagonal = np.arange(n_sensors + 1)
    matrix[diagonal, diagonal] += np.r_[np.full(n_sensors, 6.0), 0.25]
    gradient -= np.r_[6.0 * (gain - 1), 0.25 * (mix - 0.5)]
    constraint = np.r_[np.ones(n_sensors), 0.0]
    system = np.zeros((n_sensors + 2, n_sensors + 2))
    system[:-1, :-1] = matrix
    system[-1, :-1] = system[:-1, -1] = constraint
    step = np.linalg.solve(system, np.r_[gradient, 0.0])[:-1]
    # If the conductivity solution reaches an endpoint, profile again with
    # that step fixed so the fitted gains satisfy the constrained update.
    change = np.clip(mix + step[-1], 0, 1) - mix
    if change != step[-1]:
        keep = np.r_[np.arange(n_sensors), n_sensors + 1]
        step[:-1] = np.linalg.solve(system[np.ix_(keep, keep)],
                                    np.r_[gradient[:-1] - matrix[:-1, -1] * change, 0.0])[:-1]
    return step[:-1], change
PY
# step 11
cat >> unet.py <<'PY'


def reconstruct(model, voltage, noise):
    profiles, fields = source_dictionary(model)
    n_sites = len(model.xyz)
    n_widths = len(profiles) // n_sites
    n_events, n_sensors = voltage.shape
    rows = np.arange(n_events)
    gain = np.ones(n_sensors)
    mix = 0.5

    median = np.median(voltage, axis=1, keepdims=True)
    scale = 1.4826 * np.median(np.abs(voltage - median), axis=1, keepdims=True)
    scale = np.maximum(scale, np.mean(noise, axis=1, keepdims=True))
    broad = np.hypot(noise, 2.8 * scale)
    screen_voltage = np.clip(voltage, median - 4 * scale, median + 4 * scale)
    fraction = 0.08
    retained = None
    precision = None

    for iteration in range(10):
        lead = (fields[:, 0] + mix * (fields[:, 1] - fields[:, 0])) * gain[None, :, None]
        inflation = (0.20, 0.13, 0.075, 0.035)[min(iteration, 3)] if iteration < 4 else 0
        working_noise = np.hypot(noise, inflation * scale)
        base_precision = 1 / working_noise**2
        if precision is None:
            screening = base_precision
        else:
            # Leave some influence for previously rejected sensors during the
            # global search. The candidate fit itself uses the mixture model.
            screening = np.minimum(base_precision, precision + 0.08 * base_precision)
        count = min(144 if iteration >= 8 else 88, len(profiles))
        new = scan(lead, screen_voltage if iteration == 0 else voltage, screening, count)
        candidates = merge_candidates(new, retained, count)
        evidence, moments, posterior_moments, weights, inliers = fit_candidates(
            lead, candidates, voltage, working_noise, broad, fraction,
            13 if iteration >= 8 else 9, screening)
        best = evidence.argmax(axis=1)
        rank = np.argsort(-evidence, axis=1, kind="stable")[:, :36]
        retained = np.take_along_axis(candidates, rank, axis=1)
        precision = weights[rows, best]
        fraction = float(np.clip(np.mean(1 - inliers[rows, best]), 0.012, 0.25))

        if iteration < 8:
            step, mix_step = calibrate(fields, candidates[rows, best],
                                       moments[rows, best], precision,
                                       voltage, gain, mix, n_sites)
            damping = min(0.90, 0.20 / max(np.max(np.abs(step)), 1e-12))
            gain = np.clip(gain + damping * step, 0.56, 1.75)
            gain /= gain.mean()
            mix += damping * mix_step

    # Estimate the width distribution from the session's soft assignments.
    # A smooth, positive prior still allows widths with few confident matches.
    width_index = candidates // n_sites
    width_prior = np.ones(n_widths)
    width_prior[[0, -1]] = 0.5
    base_prior = width_prior / width_prior.sum()
    kernel = np.exp(-0.5 * ((np.arange(n_widths)[:, None] - np.arange(n_widths)) / 1.25)**2)
    kernel /= kernel.sum(axis=0, keepdims=True)
    relative = np.exp(evidence - evidence.max(axis=1, keepdims=True))
    for _ in range(5):
        probability = relative * width_prior[width_index]
        probability /= probability.sum(axis=1, keepdims=True)
        occupancy = np.bincount(width_index.ravel(), weights=probability.ravel(), minlength=n_widths)
        width_prior = (0.88 * (kernel @ occupancy) / n_events + 0.12 * base_prior)

    currents = np.empty((n_events, n_sites, 3))
    for row in range(n_events):
        shapes = profiles[candidates[row]]
        mass = probability[row]
        moment = posterior_moments[row]
        estimate = (moment * mass[:, None]).T @ shapes
        peak = np.linalg.norm(estimate, axis=0).max()
        expected_peak = mass @ (shapes.max(axis=1) * np.linalg.norm(moment, axis=1))
        # Partial peak correction compensates for averaging uncertain centres.
        estimate *= np.clip((expected_peak / max(peak, 1e-20)) ** 0.35, 1, 1.18)
        norm = np.linalg.norm(estimate)
        if norm < 1e-12:
            estimate[0] = 0.6 * shapes[best[row]]
            norm = np.linalg.norm(estimate)
        currents[row] = estimate.T * (np.clip(norm, 0.05 + 1e-9, 4.0 - 1e-9) / norm)
    return currents
PY
# step 25
python3 - <<'PY'
p='unet.py'
s=open(p).read().replace('from scipy.special import ndtr','from scipy.special import expit, ndtr')
start=s.index('def contamination(')
end=s.index('def fit_candidates(',start)
s=s[:start]+s[end:]
s=s.replace('a = design.transpose(0, 1, 3, 2)','a = np.ascontiguousarray(design.transpose(0, 1, 3, 2))')
s=s.replace('        weights = np.broadcast_to(initial_weights[block, None], design.shape[:-1])\n        for _ in range(steps):','''        narrow_precision = 1 / s**2
        broad_precision = 1 / t**2
        precision_gap = narrow_precision - broad_precision
        log_prior = np.log1p(-fraction)
        log_odds = log_prior - np.log(fraction * s / t)
        weights = np.broadcast_to(initial_weights[block, None], design.shape[:-1])
        for _ in range(steps):''')
s=s.replace('            likelihood, weights, inlier = contamination(residual, s, t, fraction)','''            half_square = 0.5 * residual**2
            odds = log_odds - half_square * precision_gap
            inlier = expit(odds)
            weights = broad_precision + inlier * precision_gap
        likelihood = log_prior - half_square * narrow_precision + np.logaddexp(0, -odds)''')
open(p,'w').write(s)
PY
# step 35
python3 - <<'PY'
p='unet.py'
s=open(p).read()
s=s.replace('        log_odds = log_prior - np.log(fraction * s / t)','        broad_log_prior = np.log(fraction * s / t)\n        log_odds = log_prior - broad_log_prior')
s=s.replace('        likelihood = log_prior - half_square * narrow_precision + np.logaddexp(0, -odds)','''        likelihood = np.logaddexp(log_prior - half_square * narrow_precision,
                                  broad_log_prior - half_square * broad_precision)''')
s=s.replace('        fisher = np.einsum("bkmi,bkm,bkmj->bkij", design, weights, design)','''        gram = np.einsum("bkcm,bkm->bkc", products, weights)
        fisher = np.empty((*gram.shape[:2], 3, 3))
        fisher[..., i, j] = gram
        fisher[..., j, i] = gram''')
s=s.replace('0.20 / max(np.max(np.abs(step)), 1e-12)','0.27 / max(np.max(np.abs(step)), 1e-12)')
s=s.replace('    currents = np.empty((n_events, n_sites, 3))','''    probability = relative * width_prior[width_index]
    probability /= probability.sum(axis=1, keepdims=True)
    currents = np.empty((n_events, n_sites, 3))''')
s=s.replace('** 0.35, 1, 1.18','** 0.15, 1, 1.08')
open(p,'w').write(s)

p='EEG_forward_model.py'
s=open(p).read().replace('        th_threads = torch.get_num_threads()\n        if th_threads > 2:', '        if torch.get_num_threads() > 2:')
open(p,'w').write(s)
PY
# step 37
python3 - <<'PY'
p='unet.py'
s=open(p).read().replace('''        radial_variance = np.sum(unit * np.linalg.solve(fisher, unit[..., None])[..., 0],
                                 axis=-1)''','''        radial_covariance = np.linalg.solve(fisher, unit[..., None])[..., 0]
        radial_variance = np.sum(unit * radial_covariance, axis=-1)''').replace('''        results.append((log_evidence, moment, unit * posterior_norm[..., None], weights, inlier))''','''        posterior_moment = moment + radial_covariance * (
            (posterior_norm - norm) / radial_sd**2)[..., None]
        posterior_length = np.linalg.norm(posterior_moment, axis=-1)
        posterior_moment *= (np.clip(posterior_length, 0.6, 1.6)
                             / np.maximum(posterior_length, 1e-12))[..., None]
        results.append((log_evidence, moment, posterior_moment, weights, inlier))''')
open(p,'w').write(s)
PY
# step 46
python3 - <<'PY'
p='unet.py'
s=open(p).read().replace('            moment, det = normal_solve(gram, rhs)','            moment, _ = normal_solve(gram, rhs)')
start=s.index('        fisher = np.empty(')
end=s.index('        radial_variance = ',start)
s=s[:start]+'        radial_covariance, det = normal_solve(gram, unit)\n'+s[end:]
open(p,'w').write(s)
PY
# step 58
sed -i 's/self.volume_to_vector(volume).flatten(1).numpy()/self.volume_to_vector(volume).flatten(1).detach().numpy()/' EEG_forward_model.py
