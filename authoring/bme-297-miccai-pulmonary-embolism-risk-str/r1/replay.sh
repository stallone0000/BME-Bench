python3 - <<'PY'
from pathlib import Path
for name in ('vn_g.py', 'scores.py'):
    p = Path(name)
    p.write_bytes(p.read_bytes().split(b'# EXTEND BELOW\n')[0] + b'# EXTEND BELOW\n')
PY
cat >> vn_g.py <<'PY'
from scipy.ndimage import gaussian_filter1d

from _profiles import fill_missing, matched_attenuation


def register(case):
    """Combine radius and attenuation evidence over each rigid motion block."""
    level = case["level"]
    parent = case["parent"]
    block = np.full(len(level), -1)
    lobar = np.flatnonzero(level == 3)
    block[lobar] = lobar
    block[level == 4] = parent[level == 4]

    # Log radii turn the delayed calibration factor into an intercept.
    log_radius = np.log(np.maximum(case["radius"], 1e-6))
    fine = gaussian_filter1d(log_radius, 0.65, axis=-1, mode="nearest")
    broad = gaussian_filter1d(log_radius, 2.65, axis=-1, mode="nearest")
    radius_features = fine - broad

    blood = case["blood"][..., None]
    deficit = (45 + blood - case["hu"]) / blood
    sigma = case["noise"] / blood
    filled = fill_missing(deficit)
    smooth = gaussian_filter1d(filled, 1.15, axis=-1, mode="nearest")
    filled = np.clip(filled, smooth - 3.6 * sigma, smooth + 3.6 * sigma)
    attenuation, _ = matched_attenuation(filled, case["psf"])
    attenuation -= gaussian_filter1d(attenuation, 6.0, axis=-1, mode="nearest")
    coverage = gaussian_filter1d(np.isfinite(deficit).astype(float), 1.3, axis=-1)
    stations = np.arange(5, 35)
    scores = np.empty((len(level), 7))
    for index, offset in enumerate(range(-3, 4)):
        first = radius_features[:, 0, stations]
        second = radius_features[:, 1, stations + offset]
        r = _correlation(first, second, 1.0, floor=0.000004)

        first = attenuation[:, 0, stations]
        second = attenuation[:, 1, stations + offset]
        weight = coverage[:, 0, stations] * coverage[:, 1, stations + offset]
        # The noise floor makes flat or poorly enhanced rows carry little HU evidence.
        floor = (0.42 * sigma[:, 0, 0]) * (0.42 * sigma[:, 1, 0])
        a = _correlation(first, second, weight, floor)
        scores[:, index] = 8.0 * r + 18.0 * np.maximum(a - 0.18, 0.0) ** 2

    shifts = np.empty(len(level), dtype=np.int64)
    for label in np.r_[-1, lobar]:
        rows = block == label
        evidence = scores[rows].sum(axis=0)
        shifts[rows] = np.argmax(evidence - 1e-7 * np.abs(np.arange(-3, 4))) - 3
    return shifts


def _correlation(first, second, weight, floor):
    # Using a common window for the two channels avoids counting guards or
    # clamped samples as extra evidence for any candidate shift.
    cross = np.mean(weight * first * second, axis=-1)
    variance = np.mean(weight * first**2, axis=-1) * np.mean(weight * second**2, axis=-1)
    return cross / np.sqrt(variance + floor**2)
PY
cat > _profiles.py <<'PY'
"""Numerical utilities for paired arterial profiles."""

import numpy as np
from scipy.ndimage import gaussian_filter1d


def fill_missing(values):
    filled = values.copy()
    stations = np.arange(filled.shape[-1])
    for line in filled.reshape(-1, len(stations)):
        good = np.isfinite(line)
        if not good.all():
            line[~good] = np.interp(stations[~good], stations[good], line[good]) if good.any() else 0
    return filled


def matched_attenuation(values, psf):
    """Smooth both passes to a common axial resolution."""
    extra = np.sqrt(np.max(psf)**2 - psf**2 + 0.85**2)
    matched = np.stack([
        gaussian_filter1d(values[:, p], s, axis=-1, mode="nearest")
        for p, s in enumerate(extra)
    ], axis=1)
    return matched, extra
PY
cat >> scores.py <<'PY'
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from _profiles import fill_missing, matched_attenuation


def _cast_library():
    """Sample compact casts with independent proximal and distal shoulders."""
    profiles = []
    for width in range(2, 22):
        x = np.arange(1, width + 1)
        # Densely sample symmetric shapes, with additional asymmetric shoulders.
        pairs = {(a, a) for a in range(1, (width + 3) // 2)}
        for a in {1, 2, 3, round(width / 4) + 1, round(width / 2) + 1}:
            for b in {1, 2, 3, round(width / 3) + 1, round(2 * width / 3) + 1}:
                if a + b <= width + 1:
                    pairs.update(((a, b), (b, a)))
        # Include a triangle with its tip between stations.
        pairs.add(((width + 1) / 2, (width + 1) / 2))
        shapes = [np.minimum(1, np.minimum(x / a, x[::-1] / b)) for a, b in sorted(pairs)]
        for shape in shapes:
            for start in range(33 - width):
                profile = np.zeros(32)
                profile[start:start + width] = shape / shape.max()
                profiles.append(profile)
    return np.asarray(profiles, dtype=np.float32)


_CASTS = _cast_library()
_AXIAL = np.linspace(-1, 1, 32, dtype=np.float32)
_BASELINE = np.stack((np.ones_like(_AXIAL), _AXIAL), axis=-1)
_BASELINE_PRECISION = np.diag([1 / 0.075**2, 1 / 0.06**2]).astype(np.float32)


def _observations(case):
    blood = case["blood"][..., None]
    data = (45 + blood - case["hu"]) / blood
    sigma = np.maximum(case["noise"] / blood, 0.002)
    valid = np.isfinite(data)
    filled = fill_missing(data)

    padded = np.pad(filled, ((0, 0), (0, 0), (1, 1)), mode="edge")
    left, right = padded[..., :-2], padded[..., 2:]
    spike = np.maximum(filled - np.maximum(left, right), np.minimum(left, right) - filled)
    valid &= spike < 4.3 * sigma + 0.035
    filled = fill_missing(np.where(valid, filled, np.nan))

    matched, extra = matched_attenuation(filled, case["psf"])
    difference = matched[:, 0] - matched[:, 1]
    # Use relatively well-enhanced regions to estimate the baseline difference.
    clean = np.max(matched, axis=1)
    keep = clean <= np.quantile(clean, 0.58, axis=-1, keepdims=True)
    weights = keep.astype(float) + 0.025
    design = _BASELINE
    system = design.T @ (weights[..., None] * design) + np.diag([0.1, 1.0])
    coeff = np.linalg.solve(system, (design.T @ (weights * difference)[..., None]))
    difference -= (design @ coeff)[..., 0]

    # Mixing lowers attenuation in the affected pass. Compare the passes at a
    # common resolution so an ordinary blurred shoulder does not look like mixing.
    kernel = gaussian_filter1d(np.eye(25)[12][None, :], extra[0], mode="constant")[0]
    other = gaussian_filter1d(np.eye(25)[12][None, :], extra[1], mode="constant")[0]
    diff_noise = np.sqrt((sigma[:, 0] * np.linalg.norm(kernel))**2
                         + (sigma[:, 1] * np.linalg.norm(other))**2)
    excess = np.stack((difference, -difference), axis=1)
    excess = maximum_filter1d(excess, size=3, axis=-1, mode="nearest")
    cutoff = 2.0 * diff_noise[:, None] + 0.021
    mixing_weight = 1 / (1 + (np.maximum(excess, 0) / cutoff)**6)
    weight = valid * mixing_weight / sigma**2
    return filled.astype(np.float32), weight.astype(np.float32), sigma


def _profile_likelihood(data, weight, psf):
    """Profile out affine enhancement for every candidate and shared amplitude."""
    n = len(data)
    gain = np.zeros((n, len(_CASTS)), dtype=np.float32)
    precision = np.zeros_like(gain)
    for p, blur in enumerate(psf):
        y, w = data[:, p], weight[:, p]
        design = _BASELINE
        system = design.T @ (w[..., None] * design) + _BASELINE_PRECISION
        inverse = np.linalg.inv(system)
        coeff = (inverse @ (design.T @ (w * y)[..., None]))[..., 0]
        baseline = coeff @ design.T
        signal = gaussian_filter1d(_CASTS, blur, axis=-1, mode="constant")
        # The unobstructed enhancement sets the amplitude scale in each pass.
        scale = np.clip(1 - baseline, 0.78, 1.22)
        effective = w * scale
        cross = np.concatenate((effective * (y - baseline), effective, effective * _AXIAL))
        corr, moment, slope = np.split(cross @ signal.T, 3)
        norm = (effective * scale) @ (signal**2).T
        gain += corr
        precision += (norm - inverse[:, 0, 0, None] * moment**2
                      - 2 * inverse[:, 0, 1, None] * moment * slope
                      - inverse[:, 1, 1, None] * slope**2)
    return gain, np.maximum(precision, 1e-6)


def recover(case, shifts):
    """Estimate a shared pre-blur clot profile in reference station order."""
    data, weight, sigma = _observations(case)
    gain, precision = _profile_likelihood(data, weight, case["psf"])
    amplitude = np.clip(gain / precision, 0, 1.06)
    improvement = amplitude * (2 * gain - precision * amplitude)
    result = np.zeros((len(shifts), 32), dtype=np.float64)
    best = np.argmax(improvement, axis=1)
    rows = np.flatnonzero(
        (improvement[np.arange(len(best)), best] > 16)
        & (amplitude[np.arange(len(best)), best] > 0.085)
    )
    if not len(rows):
        return result

    # Refit a short list with the multiplicative enhancement model. Integration
    # over nearby casts avoids committing to a poorly resolved single shoulder.
    count = 24
    candidates = np.argpartition(improvement[rows], -count, axis=1)[:, -count:]
    casts = _CASTS[candidates]
    estimates = amplitude[rows[:, None], candidates]
    profiles, loss = _refit_casts(casts, estimates, data[rows], weight[rows], case["psf"])
    probability = np.exp(-0.5 * (loss - loss.min(axis=1, keepdims=True)) / 1.15)
    probability /= probability.sum(axis=1, keepdims=True)
    fit = np.sum(probability[..., None] * profiles, axis=1)
    support = np.sum(probability[..., None] * (casts > 0), axis=1)
    fit[(support < 0.64) | (fit < 0.016)] = 0
    peak = fit.max(axis=1)
    near_complete = (probability * (profiles.max(axis=-1) >= 0.978)).sum(axis=1) >= 0.52
    fit[near_complete] /= np.maximum(peak[near_complete, None], 1e-6)
    result[rows] = np.clip(fit, 0, 1)
    return result


def _refit_casts(casts, amplitudes, data, weight, psf):
    response = np.stack([
        gaussian_filter1d(casts, blur, axis=-1, mode="constant")
        for blur in psf
    ], axis=2)
    y = data[:, None]
    w = weight[:, None]
    for _ in range(3):
        modeled = amplitudes[..., None, None] * response
        design = (1 - modeled)[..., None] * _BASELINE
        weighted_design = np.swapaxes(design * w[..., None], -1, -2)
        normal = weighted_design @ design + _BASELINE_PRECISION
        coeff = np.linalg.solve(normal, weighted_design @ (y - modeled)[..., None])
        baseline = (_BASELINE @ coeff)[..., 0]
        slope = response * (1 - baseline)
        variance = np.sum(w * slope**2, axis=(-2, -1))
        amplitudes = np.clip(np.sum(w * slope * (y - baseline), axis=(-2, -1))
                             / np.maximum(variance, 1e-6), 0, 1.08)
    error = y - baseline - amplitudes[..., None, None] * slope
    loss = np.sum(w * error**2, axis=(-2, -1))
    loss += np.sum((coeff[..., 0]**2 * _BASELINE_PRECISION.diagonal()), axis=(-2, -1))
    loss += (np.maximum(amplitudes - 1, 0) / 0.045)**2
    return casts * np.minimum(amplitudes[..., None], 1), loss
PY
sed -i 's/case\["noise"\] \/ blood/case["noise"][None, :, None] \/ blood/' vn_g.py scores.py
python3 - <<'PY'
from pathlib import Path
p=Path("scores.py")
s=p.read_text()
s=s.replace('range(2, 22)', 'range(2, 19)')
s=s.replace('pairs.update(((a, b), (b, a)))','''if max(a, b) <= 2 * min(a, b) + 1:
                        pairs.update(((a, b), (b, a)))''')
s=s.replace('return filled.astype(np.float32), weight.astype(np.float32), sigma','''return filled.astype(np.float32), weight.astype(np.float32), (valid / sigma**2).astype(np.float32)''')
a=s.index('def _profile_likelihood')
b=s.index('def _refit_casts',a)
s=s[:a]+'''def _profile_likelihood(y, w, signal):
    """Profile out affine enhancement for every candidate and shared amplitude."""
    design = _BASELINE
    system = design.T @ (w[..., None] * design) + _BASELINE_PRECISION
    inverse = np.linalg.inv(system)
    coeff = (inverse @ (design.T @ (w * y)[..., None]))[..., 0]
    baseline = coeff @ design.T
    effective = w * np.clip(1 - baseline, 0.78, 1.22)
    cross = np.concatenate((effective * (y - baseline), effective, effective * _AXIAL))
    gain, moment, slope = np.split(cross @ signal.T, 3)
    norm = ((effective**2 / np.maximum(w, 1e-8)) @ (signal**2).T)
    precision = (norm - inverse[:, 0, 0, None] * moment**2
                 - 2 * inverse[:, 0, 1, None] * moment * slope
                 - inverse[:, 1, 1, None] * slope**2)
    return gain, np.maximum(precision, 1e-6), baseline


def _screen(gain, precision):
    amplitude = np.clip(gain / precision, 0, 1.08)
    return amplitude * (2 * gain - precision * amplitude), amplitude


def _top(score, count):
    return np.argpartition(score, -count, axis=-1)[:, -count:]


def recover(case, shifts):
    """Estimate a shared pre-blur clot profile in reference station order."""
    data, weight, full_weight = _observations(case)
    psf = case["psf"]
    blurred = [gaussian_filter1d(_CASTS, s, axis=-1, mode="constant") for s in psf]
    weighted = [_profile_likelihood(data[:, p], weight[:, p], blurred[p]) for p in range(2)]
    gain, precision = [weighted[0][i] + weighted[1][i] for i in range(2)]
    improvement, amplitude = _screen(gain, precision)
    result = np.zeros((len(shifts), 32), dtype=np.float64)
    best = np.argmax(improvement, axis=1)
    rows = np.flatnonzero(
        (improvement[np.arange(len(best)), best] > 18)
        & (amplitude[np.arange(len(best)), best] > 0.095)
    )
    if not len(rows):
        return result

    y = data[rows]
    w = full_weight[rows]
    masked = weight[rows]
    full = [_profile_likelihood(y[:, p], w[:, p], blurred[p]) for p in range(2)]
    single = [_screen(*fit[:2]) for fit in full]
    clean, clean_amp = _screen(full[0][0] + full[1][0], full[0][1] + full[1][1])
    candidates = np.concatenate([_top(improvement[rows], 16), _top(clean, 10),
                                 *(_top(score, 6) for score, _ in single)], axis=1)
    casts = _CASTS[candidates]
    estimates = np.maximum(amplitude[rows[:, None], candidates], 0.10)
    profiles, weighted_loss = _refit_casts(casts, estimates, y, masked, psf)
    # The null model gives each pass its own transient defect and allows a
    # pass to be clear. Its score is compared with a common cast plus mixing.
    null_loss = np.zeros(len(rows))
    for p, (score, amp) in enumerate(single):
        ids = _top(score, 8)
        _, losses = _refit_casts(_CASTS[ids], np.take_along_axis(amp, ids, axis=1),
                                  y[:, p:p+1], w[:, p:p+1], psf[p:p+1])
        background = full[p][2]
        clear = np.sum(w[:, p] * (y[:, p] - background)**2, axis=-1)
        fit_loss = losses.min(axis=1)
        null_loss += np.minimum(clear, fit_loss + 11)

    # Test several distinct common casts against the full observations.
    clean_ids = np.arange(16, 26)
    shortlist = np.concatenate([_top(-weighted_loss, 10),
                                np.broadcast_to(clean_ids, (len(rows), len(clean_ids)))], axis=1)
    profiles = profiles[np.arange(len(rows))[:, None], shortlist]
    casts = casts[np.arange(len(rows))[:, None], shortlist]
    estimates = profiles.max(axis=-1)
    profiles, loss = _fit_with_mixing(casts, estimates, y, w, masked, psf)
    best_loss = loss.min(axis=1)
    accepted = best_loss + 12 < null_loss
    probability = np.exp(-0.5 * (loss - best_loss[:, None]) / 1.5)
    probability /= probability.sum(axis=1, keepdims=True)
    fit = np.sum(probability[..., None] * profiles, axis=1)
    support = np.sum(probability[..., None] * (casts > 0), axis=1)
    fit[(support < 0.73) | (fit < 0.028)] = 0
    peak = fit.max(axis=1)
    near_complete = (probability * (profiles.max(axis=-1) >= 0.965)).sum(axis=1) >= 0.52
    typical_peak = np.sum(probability * profiles.max(axis=-1), axis=-1)
    target = np.where(near_complete, 1.0, 0.65 * peak + 0.35 * typical_peak)
    fit *= (target / np.maximum(peak, 1e-6))[:, None]
    result[rows[accepted]] = np.clip(fit[accepted], 0, 1)
    return result


def _mixing_library():
    x = np.arange(32)[None, :]
    offsets = np.arange(-5, 32)[:, None]
    grid = x - offsets
    shapes = []
    for width in (4, 6, 8, 10, 12, 15, 18):
        for rise, fall in ((0.23, 0.33), (0.42, 0.42), (0.33, 0.23)):
            shapes.append(np.clip(np.minimum(grid / (rise * width),
                              (width - grid) / (fall * width)), 0, 1))
    return np.asarray(np.concatenate(shapes), dtype=np.float32)


_MIXING = _mixing_library()


def _fit_with_mixing(casts, amplitudes, data, weight, masked, psf):
    """Fit positive single-interval mixing in each pass of a shared cast."""
    y = data[:, None]
    w = weight[:, None]
    shared = np.stack([gaussian_filter1d(casts, s, axis=-1, mode="constant")
                       for s in psf], axis=2)
    # Start from a baseline estimated in regions where both passes agree.
    baseline_design = _BASELINE * (1 - amplitudes[..., None, None, None] * shared[..., None])
    design_t = np.swapaxes(baseline_design * masked[:, None, ..., None], -1, -2)
    coeff = np.linalg.solve(design_t @ baseline_design + _BASELINE_PRECISION,
                           design_t @ (y - amplitudes[..., None, None] * shared)[..., None])
    mixing = np.zeros_like(shared)
    for p, s in enumerate(psf):
        baseline = (_BASELINE @ coeff[:, :, p])[..., 0]
        patent = (1 - baseline) * (1 - amplitudes[..., None] * shared[:, :, p])
        residual = y[:, :, p] - (1 - patent)
        # Screen for a contiguous component, then use the exact multiplicative
        # and pre-blur model for its shortlisted locations.
        blurred = gaussian_filter1d(_MIXING, s, axis=-1, mode="nearest")
        blur_weight = w[:, :, p] * patent**2
        flat_shape = (-1, 32)
        corr = (w[:, :, p] * patent * residual).reshape(flat_shape) @ blurred.T
        norm = blur_weight.reshape(flat_shape) @ (blurred**2).T
        improvement, _ = _screen(corr, norm + 1e-6)
        ids = _top(improvement, 4).reshape(*casts.shape[:2], 4)
        trial = _MIXING[ids]
        k = gaussian_filter1d(trial * (1 - casts[..., None, :] * amplitudes[..., None, None]),
                              s, axis=-1, mode="nearest") * (1 - baseline[..., None, :])
        trial_weight = w[:, :, p, None, :]
        gain = np.sum(trial_weight * k * residual[..., None, :], axis=-1)
        prec = np.sum(trial_weight * k**2, axis=-1) + 1e-6
        amp = np.clip(gain / prec, 0, 0.9)
        score = amp * (2 * gain - amp * prec)
        index = score.argmax(axis=-1)[..., None]
        mix_amp = np.take_along_axis(amp, index, axis=-1)[..., 0]
        mix_amp[score.max(axis=-1) < 11] = 0
        best = np.take_along_axis(trial, index[..., None], axis=-2)[..., 0, :]
        mixing[:, :, p] = best * mix_amp[..., None]

    base = np.stack([gaussian_filter1d(mixing[:, :, p], s, axis=-1, mode="nearest")
                     for p, s in enumerate(psf)], axis=2)
    response = np.stack([gaussian_filter1d(casts * (1 - mixing[:, :, p]), s,
                                          axis=-1, mode="constant")
                         for p, s in enumerate(psf)], axis=2)
    modeled = base + amplitudes[..., None, None] * response
    for _ in range(3):
        design = (1 - modeled)[..., None] * _BASELINE
        weighted_design = np.swapaxes(design * w[..., None], -1, -2)
        coeff = np.linalg.solve(weighted_design @ design + _BASELINE_PRECISION,
                               weighted_design @ (y - modeled)[..., None])
        baseline = (_BASELINE @ coeff)[..., 0]
        corrected = (y - baseline) - base * (1 - baseline)
        signal = response * (1 - baseline)
        variance = np.sum(w * signal**2, axis=(-2, -1))
        amp = np.sum(w * signal * corrected, axis=(-2, -1)) / np.maximum(variance, 1e-6)
        amplitudes = np.clip(amp, 0, 1.06)
        modeled = base + amplitudes[..., None, None] * response
    residual = y - baseline - modeled * (1 - baseline)
    loss = np.sum(w * residual**2, axis=(-2, -1))
    loss += np.sum(coeff[..., 0]**2 * _BASELINE_PRECISION.diagonal(), axis=(-2, -1))
    loss += 11 * (mixing.max(axis=-1) > 0).sum(axis=-1)
    return casts * np.minimum(amplitudes[..., None], 1), loss


'''+s[b:]
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path("scores.py")
s=p.read_text().replace('range(2, 19)', 'range(2, 18)')
a=s.index('        for a in {1, 2, 3')
b=s.index('        # Include a triangle',a)
s=s[:a]+'''        for a, b in ((1, 2), (1, 3), (2, 3), (2, 4), (3, 5),
                     (round(width * 0.23) + 1, round(width * 0.46) + 1)):
            if a + b <= width + 1:
                pairs.update(((a, b), (b, a)))
'''+s[b:]
s=s.replace('clean, clean_amp', 'clean, _')
s=s.replace('_top(improvement[rows], 16), _top(clean, 10),\n                                 *(_top(score, 6) for score, _ in single)', '_top(improvement[rows], 18), _top(clean, 6),\n                                 *(_top(score, 2) for score, _ in single)')
s=s.replace('_top(score, 8)', '_top(score, 4)')
s=s.replace('    clean_ids = np.arange(16, 26)\n    shortlist = np.concatenate([_top(-weighted_loss, 10),\n                                np.broadcast_to(clean_ids, (len(rows), len(clean_ids)))], axis=1)\n    profiles = profiles[np.arange(len(rows))[:, None], shortlist]\n    casts = casts[np.arange(len(rows))[:, None], shortlist]\n    estimates = profiles.max(axis=-1)\n    profiles, loss = _fit_with_mixing(casts, estimates, y, w, masked, psf)\n    best_loss = loss.min(axis=1)\n    accepted = best_loss + 12 < null_loss\n    probability = np.exp(-0.5 * (loss - best_loss[:, None]) / 1.5)',
'''    shortlist = np.column_stack((_top(-weighted_loss, 3), 18 + np.argmax(
        np.take_along_axis(clean, candidates[:, 18:24], axis=1), axis=1)))
    selection = (np.arange(len(rows))[:, None], shortlist)
    _, mixed_loss = _fit_with_mixing(casts[selection], profiles[selection].max(axis=-1),
                                     y, w, masked, psf)
    # The affine, independently fitted models can also approximate a real
    # clot with overlapping mixing. Allow a modest likelihood margin.
    accepted = mixed_loss.min(axis=1) < null_loss + 3
    loss = weighted_loss
    probability = np.exp(-0.5 * (loss - loss.min(axis=1, keepdims=True)) / 1.25)''')
s=s.replace('(0.23, 0.33), (0.42, 0.42), (0.33, 0.23)', '(0.23, 0.23), (0.42, 0.42)')
s=s.replace('    return score\n','    return score\n') 
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('scores.py')
s=p.read_text()
s=s.replace('    profiles = []\n    for width','    profiles = []\n    knots = []\n    for width',1)
s=s.replace('''        shapes = [np.minimum(1, np.minimum(x / a, x[::-1] / b)) for a, b in sorted(pairs)]
        for shape in shapes:
            for start in range(33 - width):''','''        for rise, fall in sorted(pairs):
            shape = np.minimum(1, np.minimum(x / rise, x[::-1] / fall))
            for start in range(33 - width):''')
s=s.replace('''                profiles.append(profile)
    return np.asarray(profiles, dtype=np.float32)


_CASTS = _cast_library()''','''                profiles.append(profile)
                knots.append((start - 1, rise, fall, start + width))
    return np.asarray(profiles, dtype=np.float32), np.asarray(knots, dtype=np.float32)


_CASTS, _KNOTS = _cast_library()
_STATIONS = np.arange(32, dtype=np.float32)
_KNOT_STEPS = 0.48 * np.vstack((np.zeros((1, 4)), np.eye(4), -np.eye(4))).astype(np.float32)''')
s=s.replace('''    clean, _ = _screen''','''    clean, clean_amp = _screen''')
s=s.replace('''    # Test several distinct common casts against the full observations.
    shortlist = np.column_stack((_top(-weighted_loss, 3), 18 + np.argmax(
        np.take_along_axis(clean, candidates[:, 18:24], axis=1), axis=1)))
    selection = (np.arange(len(rows))[:, None], shortlist)
    _, mixed_loss = _fit_with_mixing(casts[selection], profiles[selection].max(axis=-1),
                                     y, w, masked, psf)
    # The affine, independently fitted models can also approximate a real
    # clot with overlapping mixing. Allow a modest likelihood margin.
    accepted = mixed_loss.min(axis=1) < null_loss + 3
    loss = weighted_loss
''','''    # Compare an unmixed shared fit and a shared fit with transient loss
    # against the two independent fits.
    direct_ids = _top(clean, 6)
    _, direct_loss = _refit_casts(_CASTS[direct_ids],
                                  np.take_along_axis(clean_amp, direct_ids, axis=1), y, w, psf)
    accepted = direct_loss.min(axis=1) + 9 < null_loss
    uncertain = np.flatnonzero(~accepted)
    if len(uncertain):
        shortlist = _top(-weighted_loss[uncertain], 3)
        selection = (uncertain[:, None], shortlist)
        _, mixed_loss = _fit_with_mixing(casts[selection], profiles[selection].max(axis=-1),
                                         y[uncertain], w[uncertain], masked[uncertain], psf)
        accepted[uncertain] = mixed_loss.min(axis=1) + 5 < null_loss[uncertain]

    rows = rows[accepted]
    if not len(rows):
        return result
    # Perturb the four knots locally at sub-station resolution. This lets
    # the data determine shoulder slopes and support near grid boundaries.
    shortlist = _top(-weighted_loss[accepted], 6)
    ids = np.take_along_axis(candidates[accepted], shortlist, axis=1)
    initial = np.take_along_axis(profiles[accepted].max(axis=-1), shortlist, axis=1)
    profiles, casts, loss = _fractional_casts(ids, initial, y[accepted], masked[accepted], psf)
''')
s=s.replace('''    fit[(support < 0.73) | (fit < 0.028)] = 0''','''    fit[(support < 0.79) | (fit < 0.028)] = 0''')
s=s.replace('''    result[rows[accepted]] = np.clip(fit[accepted], 0, 1)''','''    result[rows] = np.clip(fit, 0, 1)''')
pos=s.index('def _mixing_library')
s=s[:pos]+'''def _fractional_casts(ids, initial, y, w, psf):
    knots = (_KNOTS[ids][..., None, :] + _KNOT_STEPS).reshape(len(ids), -1, 4)
    start, rise, fall, stop = np.moveaxis(knots[..., None, :], -1, 0)
    casts = np.clip(np.minimum((_STATIONS - start) / rise, (stop - _STATIONS) / fall), 0, 1)
    casts /= np.maximum(casts.max(axis=-1, keepdims=True), 1e-6)
    amplitudes = np.repeat(initial, len(_KNOT_STEPS), axis=1)
    profiles, loss = _refit_casts(casts, amplitudes, y, w, psf)
    return profiles, casts, loss


'''+s[pos:]
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('scores.py')
s=p.read_text().replace('1 / 0.06**2', '1 / 0.042**2')
s=s.replace('''    _, direct_loss = _refit_casts''','''    _, direct_loss = _refit_casts''')
s=s.replace('''    accepted = direct_loss.min(axis=1) + 9 < null_loss
    uncertain''','''    direct_best = direct_loss.min(axis=1)
    accepted = direct_best + 9 < null_loss
    # Use the full noise model when a common profile explains the observed
    # samples within their stated noise. This preserves weak shoulder data.
    observed = np.count_nonzero(w, axis=(1, 2))
    compatible = accepted & (direct_best < observed + 1.35 * np.sqrt(2 * observed))
    uncertain''')
s=s.replace('''    profiles, casts, loss = _fractional_casts(ids, initial, y[accepted], masked[accepted], psf)
''','''    use_full = compatible[accepted]
    ids[use_full] = direct_ids[compatible]
    initial[use_full] = np.take_along_axis(clean_amp[compatible], ids[use_full], axis=1)
    refine_weights = np.where(use_full[:, None, None], w[accepted], masked[accepted])
    profiles, casts, loss = _fractional_casts(ids, initial, y[accepted], refine_weights, psf)
''')
s=s.replace('''    probability = np.exp(-0.5 * (loss - loss.min(axis=1, keepdims=True)) / 1.25)''','''    probability = np.exp(-0.5 * (loss - loss.min(axis=1, keepdims=True)))''')
# The principal IRLS loop also fits mildly contaminated data through the
# common-profile and artifact comparison.
a=s.index('def _refit_casts')
s=s[:a]+'''def _robust_penalty(residual, weight):
    standardized = np.abs(residual) * np.sqrt(weight)
    return np.sum(standardized**2 - np.maximum(standardized - 2.8, 0)**2, axis=(-2, -1))


'''+s[a:]
s=s.replace('''    for _ in range(3):
        modeled = amplitudes[..., None, None] * response''','''    robust_weight = w
    for _ in range(3):
        modeled = amplitudes[..., None, None] * response''')
s=s.replace('''        weighted_design = np.swapaxes(design * w[..., None], -1, -2)
        normal = weighted_design @ design + _BASELINE_PRECISION''','''        weighted_design = np.swapaxes(design * robust_weight[..., None], -1, -2)
        normal = weighted_design @ design + _BASELINE_PRECISION''')
s=s.replace('''        variance = np.sum(w * slope**2, axis=(-2, -1))
        amplitudes = np.clip(np.sum(w * slope * (y - baseline), axis=(-2, -1))
                             / np.maximum(variance, 1e-6), 0, 1.08)
    error = y - baseline - amplitudes[..., None, None] * slope
    loss = np.sum(w * error**2, axis=(-2, -1))''','''        variance = np.sum(robust_weight * slope**2, axis=(-2, -1))
        amplitudes = np.clip(np.sum(robust_weight * slope * (y - baseline), axis=(-2, -1))
                             / np.maximum(variance, 1e-6), 0, 1.08)
        error = y - baseline - amplitudes[..., None, None] * slope
        robust_weight = w * (2.8 / np.maximum(2.8, np.abs(error) * np.sqrt(w)))
    loss = _robust_penalty(error, w)''')
s=s.replace('''    loss = np.sum(w * residual**2, axis=(-2, -1))''','''    loss = _robust_penalty(residual, w)''')
s=s.replace('''        clear = np.sum(w[:, p] * (y[:, p] - background)**2, axis=-1)''','''        clear = _robust_penalty((y[:, p] - background)[:, None], w[:, p, None])''')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path("scores.py")
s=p.read_text()
s=s.replace('''    mixing = np.zeros_like(shared)
''','''    mixing_shape = np.zeros_like(shared)
    mixing_amp = np.zeros(shared.shape[:-1], dtype=shared.dtype)
''')
s=s.replace('''        mixing[:, :, p] = best * mix_amp[..., None]

    base = np.stack([gaussian_filter1d(mixing[:, :, p], s, axis=-1, mode="nearest")
                     for p, s in enumerate(psf)], axis=2)
    response = np.stack([gaussian_filter1d(casts * (1 - mixing[:, :, p]), s,
                                          axis=-1, mode="constant")
                         for p, s in enumerate(psf)], axis=2)
    modeled = base + amplitudes[..., None, None] * response
    for _ in range(3):
        design = (1 - modeled)[..., None] * _BASELINE
        weighted_design = np.swapaxes(design * w[..., None], -1, -2)
        coeff = np.linalg.solve(weighted_design @ design + _BASELINE_PRECISION,
                               weighted_design @ (y - modeled)[..., None])
        baseline = (_BASELINE @ coeff)[..., 0]
        corrected = (y - baseline) - base * (1 - baseline)
        signal = response * (1 - baseline)
        variance = np.sum(w * signal**2, axis=(-2, -1))
        amp = np.sum(w * signal * corrected, axis=(-2, -1)) / np.maximum(variance, 1e-6)
        amplitudes = np.clip(amp, 0, 1.06)
        modeled = base + amplitudes[..., None, None] * response
    residual = y - baseline - modeled * (1 - baseline)
''','''        mixing_shape[:, :, p] = best * (mix_amp[..., None] > 0)
        mixing_amp[:, :, p] = mix_amp

    artifact = np.stack([gaussian_filter1d(mixing_shape[:, :, p], s, axis=-1, mode="nearest")
                         for p, s in enumerate(psf)], axis=2)
    overlap = np.stack([gaussian_filter1d(casts * mixing_shape[:, :, p], s,
                                         axis=-1, mode="constant")
                        for p, s in enumerate(psf)], axis=2)
    persistent = amplitudes[..., None, None] * shared
    transient = artifact - amplitudes[..., None, None] * overlap
    modeled = persistent + mixing_amp[..., None] * transient
    robust_weight = w
    for _ in range(4):
        design = (1 - modeled)[..., None] * _BASELINE
        weighted_design = np.swapaxes(design * robust_weight[..., None], -1, -2)
        coeff = np.linalg.solve(weighted_design @ design + _BASELINE_PRECISION,
                                weighted_design @ (y - modeled)[..., None])
        baseline = (_BASELINE @ coeff)[..., 0]
        bright = 1 - baseline
        signal = (shared - mixing_amp[..., None] * overlap) * bright
        corrected = y - baseline - mixing_amp[..., None] * artifact * bright
        variance = np.sum(robust_weight * signal**2, axis=(-2, -1))
        amp = np.sum(robust_weight * signal * corrected, axis=(-2, -1)) / np.maximum(variance, 1e-6)
        amplitudes = np.clip(amp, 0, 1.06)

        persistent = amplitudes[..., None, None] * shared
        transient = artifact - amplitudes[..., None, None] * overlap
        signal = transient * bright
        corrected = y - baseline - persistent * bright
        variance = np.sum(robust_weight * signal**2, axis=-1)
        amp = np.sum(robust_weight * signal * corrected, axis=-1) / np.maximum(variance, 1e-6)
        mixing_amp = np.clip(amp, 0, 0.85)
        modeled = persistent + mixing_amp[..., None] * transient
        residual = y - baseline - modeled * bright
        robust_weight = w * (2.8 / np.maximum(2.8, np.abs(residual) * np.sqrt(w)))
''')
s=s.replace('''(mixing.max(axis=-1) > 0).sum(axis=-1)''','''(mixing_amp > 0).sum(axis=-1)''')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('scores.py')
s=p.read_text()
s=s.replace('''    spike = np.maximum(filled - np.maximum(left, right), np.minimum(left, right) - filled)
    valid &= spike < 4.3 * sigma + 0.035
''','''    positive = filled - np.maximum(left, right)
    negative = np.minimum(left, right) - filled
    # A narrow cast can make one sharp positive peak when the PSF is small.
    # Retain it if the other pass also has a localized attenuation deficit.
    local = gaussian_filter1d(filled, 0.9, axis=-1, mode="nearest")
    background = gaussian_filter1d(local, 4.0, axis=-1, mode="nearest")
    corroboration = np.maximum(local[:, ::-1] - background[:, ::-1] - 0.065, 0)
    cutoff = 4.3 * sigma + 0.035
    valid &= (positive < cutoff + corroboration) & (negative < cutoff)
''')
s=s.replace('''    return fill''','''    return fill''')
s=s.replace('''    return casts * np.minimum(amplitudes[..., None], 1), loss


def _robust_penalty''','''    return loss


def _robust_penalty''')
s=s.replace('''        _, mixed_loss = _fit_with_mixing''','''        mixed_loss = _fit_with_mixing''')
s=s.replace('''    coeff = np.linalg.solve(system, (design.T @ (weights * difference)[..., None]))''',
            '''    coeff = np.linalg.solve(system, design.T @ (weights * difference)[..., None])''')
s=s.replace('''    kernel = gaussian_filter1d(np.eye(25)[12][None, :], extra[0], mode="constant")[0]
    other = gaussian_filter1d(np.eye(25)[12][None, :], extra[1], mode="constant")[0]
    diff_noise = np.sqrt((sigma[:, 0] * np.linalg.norm(kernel))**2
                         + (sigma[:, 1] * np.linalg.norm(other))**2)''',
'''    pulse = np.zeros(25)
    pulse[12] = 1
    kernel_norms = [np.linalg.norm(gaussian_filter1d(pulse, s, mode="constant")) for s in extra]
    diff_noise = np.linalg.norm(sigma * np.asarray(kernel_norms)[None, :, None], axis=1)''')
s=s.replace('''    effective = w * np.clip(1 - baseline, 0.78, 1.22)
    cross =''','''    scale = np.clip(1 - baseline, 0.78, 1.22)
    effective = w * scale
    cross =''')
s=s.replace('''    norm = ((effective**2 / np.maximum(w, 1e-8)) @ (signal**2).T)''',
            '''    norm = (effective * scale) @ (signal**2).T''')
p.write_text(s)
PY
sed -i 's/    for width in range(2, 18):/    widths = (*range(2, 18), 19, 22, 25, 28, 32)\n    for width in widths:/' scores.py
sed -i 's/        pairs.add(((width + 1) \/ 2, (width + 1) \/ 2))/        pairs.add(((width + 1) \/ 2, (width + 1) \/ 2))\n        if width > 17:\n            pairs = {(1, 1), (width \/ 4, width \/ 4), ((width + 1) \/ 2, (width + 1) \/ 2)}/' scores.py
python3 - <<'PY'
from pathlib import Path
p=Path('scores.py')
s=p.read_text()
s=s.replace('''    fit *= (target / np.maximum(peak, 1e-6))[:, None]
    result''','''    peak_station = fit.argmax(axis=1)
    fit *= (target / np.maximum(peak, 1e-6))[:, None]
    complete_rows = np.flatnonzero(near_complete & (peak > 0))
    fit[complete_rows, peak_station[complete_rows]] = 1.0
    result''')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('scores.py')
s=p.read_text().replace('from scipy.ndimage import gaussian_filter1d, maximum_filter1d','from functools import lru_cache\n\nfrom scipy.ndimage import gaussian_filter1d, maximum_filter1d')
s=s.replace('def _profile_likelihood(y, w, signal):','def _profile_likelihood(y, w, signal, signal_squared):').replace('norm = (effective * scale) @ (signal**2).T','norm = (effective * scale) @ signal_squared.T')
s=s.replace('''def recover(case, shifts):''','''@lru_cache(maxsize=36)
def _screening_blur(blur_tick):
    # Quantize only the coarse search PSF. Candidate refits use the exact PSF.
    signal = gaussian_filter1d(_CASTS, blur_tick / 40, axis=-1, mode="constant")
    return signal, signal**2


def recover(case, shifts):''')
s=s.replace('''    blurred = [gaussian_filter1d(_CASTS, s, axis=-1, mode="constant") for s in psf]
    weighted = [_profile_likelihood(data[:, p], weight[:, p], blurred[p]) for p in range(2)]''','''    blurred = [_screening_blur(round(40 * s)) for s in psf]
    weighted = [_profile_likelihood(data[:, p], weight[:, p], *blurred[p]) for p in range(2)]''')
s=s.replace('''_profile_likelihood(y[:, p], w[:, p], blurred[p])''','''_profile_likelihood(y[:, p], w[:, p], *blurred[p])''')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path("scores.py")
s=p.read_text().replace('cross @ signal.T','_dot_templates(cross, signal)').replace('(effective * scale) @ signal_squared.T','_dot_templates(effective * scale, signal_squared)').replace('(w[:, :, p] * patent * residual).reshape(flat_shape) @ blurred.T','_dot_templates((w[:, :, p] * patent * residual).reshape(flat_shape), blurred)').replace('blur_weight.reshape(flat_shape) @ (blurred**2).T','_dot_templates(blur_weight.reshape(flat_shape), blurred**2)')
at=s.index('def _profile_likelihood')
s=s[:at]+'''def _dot_templates(rows, templates):
    return np.einsum("ij,kj->ik", rows, templates)


'''+s[at:]
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path("vn_g.py")
s=p.read_text().replace('    sigma = case["noise"][None, :, None] / blood',
                        '    sigma = np.maximum(case["noise"][None, :, None] / blood, 0.002)')
s=s.replace('    stations = np.arange(5, 35)','    stations = np.arange(6, 34)')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path("scores.py")
s=p.read_text().replace('''def _dot_templates(rows, templates):
    return''','''def _dot_templates(rows, templates):
    # These products reduce over 32 stations. A single-threaded contraction
    # avoids repeated BLAS thread dispatch on the short inner dimension.
    return''')
s=s.replace('''        _, losses = _refit_casts(_CASTS[ids], np.take_along_axis(amp, ids, axis=1),
                                  y[:, p:p+1], w[:, p:p+1], psf[p:p+1])
        background = full[p][2]
        clear = _robust_penalty((y[:, p] - background)[:, None], w[:, p, None])
        fit_loss = losses.min(axis=1)
        null_loss += np.minimum(clear, fit_loss + 11)
''','''        profiles_null, losses = _refit_casts(_CASTS[ids], np.take_along_axis(amp, ids, axis=1),
                                              y[:, p:p+1], w[:, p:p+1], psf[p:p+1])
        depth = profiles_null.max(axis=-1)
        fit_loss = (losses + (np.maximum(depth - 0.85, 0) / 0.055)**2).min(axis=1)
        background = full[p][2]
        clear = _robust_penalty((y[:, p] - background)[:, None], w[:, p, None])

        # A transient can continue past the cropped row. Test that extra
        # geometry only when the independent fit reaches an axial edge.
        at_edge = np.any((profiles_null[..., 0] > 0.045)
                         | (profiles_null[..., -1] > 0.045), axis=1)
        if np.any(at_edge):
            edge_y = y[at_edge, p:p+1]
            edge_w = w[at_edge, p:p+1]
            edge_blur = gaussian_filter1d(_EDGE_MIXING, psf[p], axis=-1, mode="nearest")
            edge_gain, edge_precision, _ = _profile_likelihood(
                edge_y[:, 0], edge_w[:, 0], edge_blur, edge_blur**2)
            edge_score, edge_amp = _screen(edge_gain, edge_precision)
            edge_ids = _top(edge_score, 4)
            _, edge_loss = _refit_casts(_EDGE_MIXING[edge_ids],
                                        np.take_along_axis(edge_amp, edge_ids, axis=1),
                                        edge_y, edge_w, psf[p:p+1], continuation="nearest",
                                        ceiling=0.85)
            fit_loss[at_edge] = np.minimum(fit_loss[at_edge], edge_loss.min(axis=1))
        null_loss += np.minimum(clear, fit_loss + 11)
''')
s=s.replace('''_MIXING = _mixing_library()''','''_MIXING = _mixing_library()
_EDGE_MIXING = _MIXING[(_MIXING[:, 0] > 0) | (_MIXING[:, -1] > 0)]''')
s=s.replace('''def _refit_casts(casts, amplitudes, data, weight, psf):''',
            '''def _refit_casts(casts, amplitudes, data, weight, psf, continuation="constant", ceiling=1.08):''')
s=s.replace('''gaussian_filter1d(casts, blur, axis=-1, mode="constant")''',
            '''gaussian_filter1d(casts, blur, axis=-1, mode=continuation)''')
s=s.replace('''/ np.maximum(variance, 1e-6), 0, 1.08)''',
            '''/ np.maximum(variance, 1e-6), 0, ceiling)''')
p.write_text(s)
PY
