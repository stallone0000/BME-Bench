# record 56
cat > network/reconstruction.py <<'PY'
"""Fit the subject's calibrated waveforms to the retained receiver samples."""

import math

import numpy as np
from numba import njit


# The first six fitted coordinates are effort, trigger offset, QRS width,
# repolarization offset, pulse offset and electrical amplitude, respectively.
_LOWER = np.array([-1., -10., -.25, -12., -6., -.055, -.16])
_UPPER = np.array([1., 10., .25, 12., 6., .055, .16])
_SPREAD = np.array([2., 18., .20, 10., 5.0, .034, .043])
_BASELINE_SPREAD = np.array([.18, .11, .085, .055, .032, .017, .009])
_TIME = np.arange(200, dtype=np.float64)
_BASELINE = np.cos(np.pi / 200 * (_TIME[:, None] + .5) * np.arange(len(_BASELINE_SPREAD)))
_LATE = np.clip((_TIME - 96) / 23, 0, 1)
_LATE = _LATE**2 * (3 - 2 * _LATE)


def _slopes(values, axis):
    values = np.moveaxis(values, axis, -1)
    slopes = np.empty_like(values)
    slopes[..., 1:-1] = (values[..., 2:] - values[..., :-2]) / 2
    slopes[..., 0] = (-3 * values[..., 0] + 4 * values[..., 1] - values[..., 2]) / 2
    slopes[..., -1] = (3 * values[..., -1] - 4 * values[..., -2] + values[..., -3]) / 2
    return np.moveaxis(slopes, -1, axis)


def _prepare(calibration):
    # Decompose the late waveform with a smooth crossfade so its displacement
    # does not translate the whole ST segment along with the T wave.
    late = calibration * _LATE
    late[:, :, 12] = 0
    parts = np.stack((calibration - late, late), axis=-2)
    time_slopes = _slopes(parts, -1)
    values = np.stack((parts, time_slopes), axis=-1)
    return np.ascontiguousarray(np.stack((values, _slopes(values, 1)), axis=-1))


@njit
def _hermite(y0, y1, m0, m1, x):
    delta = y1 - y0
    a = 3 * delta - 2 * m0 - m1
    b = -2 * delta + m0 + m1
    return y0 + x * (m0 + x * (a + x * b)), m0 + x * (2 * a + 3 * x * b)


@njit
def _effort_curve(templates, effort):
    position = (effort + 1) * 4
    index = min(7, max(0, int(position)))
    fraction = position - index
    channels = templates.shape[1]
    curve = np.empty((channels, 2, 200, 2, 2))
    for channel in range(channels):
        for part in range(2):
            for sample in range(200):
                for kind in range(2):
                    y0, m0 = templates[index, channel, part, sample, kind]
                    y1, m1 = templates[index + 1, channel, part, sample, kind]
                    value, gradient = _hermite(y0, y1, m0, m1, fraction)
                    curve[channel, part, sample, kind, 0] = value
                    curve[channel, part, sample, kind, 1] = 4 * gradient
    return curve


@njit
def _sample(curve, time):
    index = min(198, max(0, int(time)))
    fraction = min(1., max(0., time - index))
    value, time_gradient = _hermite(
        curve[index, 0, 0], curve[index + 1, 0, 0],
        curve[index, 1, 0], curve[index + 1, 1, 0], fraction
    )
    effort_gradient, _ = _hermite(
        curve[index, 0, 1], curve[index + 1, 0, 1],
        curve[index, 1, 1], curve[index + 1, 1, 1], fraction
    )
    if time < 0 or time > 199:
        time_gradient = 0.
    return value, time_gradient, effort_gradient


@njit
def _qrs_time(time, width):
    relative = time - 70
    # Full dilation in the QRS complex, tapered into the neighboring waves.
    edge = min(1., max(0., (abs(relative) - 15) / 15))
    taper = 1 - edge * edge * (3 - 2 * edge)
    taper_gradient = -6 * edge * (1 - edge) / 15
    scale = 1 / (1 + width) - 1
    return (
        time + relative * taper * scale,
        1 + (taper + abs(relative) * taper_gradient) * scale,
        -relative * taper / (1 + width)**2,
    )


@njit
def _predict(curve, parameters, optical):
    channels = curve.shape[0]
    values = np.empty((channels, 200))
    derivatives = np.zeros((channels, 200, 7))
    for sample in range(200):
        time = sample - parameters[1]
        qrs_time, shift_gradient, width_gradient = _qrs_time(time, parameters[2])
        for channel in range(channels):
            if optical[channel]:
                pulse, slope, effort = _sample(curve[channel, 0], time - parameters[4])
                amplitude = 1 + parameters[6]
                values[channel, sample] = amplitude * pulse
                derivatives[channel, sample, 0] = amplitude * effort
                derivatives[channel, sample, 1] = -amplitude * slope
                derivatives[channel, sample, 4] = -amplitude * slope
                derivatives[channel, sample, 6] = pulse
            else:
                early, slope, effort = _sample(curve[channel, 0], qrs_time)
                late, late_slope, late_effort = _sample(
                    curve[channel, 1], time - parameters[3]
                )
                amplitude = 1 + parameters[5]
                values[channel, sample] = amplitude * (early + late)
                derivatives[channel, sample, 0] = amplitude * (effort + late_effort)
                derivatives[channel, sample, 1] = -amplitude * (slope * shift_gradient + late_slope)
                derivatives[channel, sample, 2] = amplitude * slope * width_gradient
                derivatives[channel, sample, 3] = -amplitude * late_slope
                derivatives[channel, sample, 5] = early + late
    return values, derivatives


def _observations(wearable, missing, optical):
    packets = np.repeat(~missing, 25, axis=-1)
    offsets = np.arange(200) % 25
    # The learned patch projection is less reliable near patch boundaries.
    reliability = np.ones(200)
    reliability[(offsets == 0) | (offsets == 24)] = .35
    reliability[(offsets == 1) | (offsets == 23)] = .65
    good_difference = packets[..., :-2] & packets[..., 1:-1] & packets[..., 2:]
    good_difference &= (offsets[1:-1] >= 2) & (offsets[1:-1] <= 22)
    differences = np.diff(wearable, n=2, axis=-1)
    noise = np.empty(wearable.shape[:2])
    for beat in range(len(wearable)):
        for channel in range(wearable.shape[1]):
            sample = differences[beat, channel, good_difference[beat, channel]]
            floor = .017 if optical[channel] else .020
            deviation = np.median(np.abs(sample - np.median(sample))) if len(sample) else 0
            noise[beat, channel] = np.clip(np.hypot(floor, .83 * deviation), floor, .085)
    return packets, packets * reliability, noise


def _difference_features(values, valid, optical, early_only):
    """Use within-trace differences to screen offsets without a baseline fit."""
    indices = np.arange(6, 194, 3)
    radius = np.where(optical, 7, 4)[:, None]
    left = np.maximum(0, indices - radius)
    right = np.minimum(199, indices + radius)
    channels = np.arange(len(optical))[:, None]
    features = (values[..., channels, right] - values[..., channels, left])
    usable = valid[..., channels, right] & valid[..., channels, left]
    edge_distance = np.minimum(left % 25, 24 - left % 25)
    edge_distance = np.minimum(edge_distance, np.minimum(right % 25, 24 - right % 25))
    weights = usable * np.where(edge_distance < 1, .45, np.where(edge_distance < 2, .75, 1.))
    if early_only:
        weights *= np.where(optical[:, None], 1., np.where(indices < 101, 1., .09))
    return np.ascontiguousarray(features), np.ascontiguousarray(weights)


@njit
def _make_bank(templates, optical, efforts, shifts, widths, pulse_shifts):
    count = len(efforts) * len(shifts) * len(widths)
    ecg = np.empty((2, count, len(optical), 200))
    ppg = np.empty((2, len(efforts), len(pulse_shifts), 200))
    for pattern in range(2):
        for effort_index, effort in enumerate(efforts):
            curve = _effort_curve(templates[pattern], effort)
            for shift_index, shift in enumerate(shifts):
                for width_index, width in enumerate(widths):
                    index = (effort_index * len(shifts) + shift_index) * len(widths) + width_index
                    for channel in range(len(optical)):
                        if optical[channel]:
                            ecg[pattern, index, channel] = 0
                            continue
                        for sample in range(200):
                            time = sample - shift
                            warped, _, _ = _qrs_time(time, width)
                            early, _, _ = _sample(curve[channel, 0], warped)
                            late, _, _ = _sample(curve[channel, 1], time)
                            ecg[pattern, index, channel, sample] = early + late
            for offset_index, offset in enumerate(pulse_shifts):
                for sample in range(200):
                    value, _, _ = _sample(curve[-1, 0], sample - offset)
                    ppg[pattern, effort_index, offset_index, sample] = value
    return ecg, ppg


@njit
def _difference_cost(observed, predicted, weights, noise, gain):
    # A Cauchy loss limits the effect of localized contact artifacts.
    cost = 0.
    scale = 3 * noise
    for sample in range(len(observed)):
        if weights[sample] > 0:
            error = (observed[sample] - gain * predicted[sample]) / scale
            cost += weights[sample] * math.log1p(error * error)
    return cost


@njit
def _screen(ecg, pulse, observed, weights, noise, gains, shifts, widths, pulse_offsets):
    beats, channels, _ = observed.shape
    effort_count = pulse.shape[1]
    scores = np.empty((beats, 2, ecg.shape[1]))
    arrivals = np.empty(scores.shape)
    for beat in range(beats):
        for pattern in range(2):
            for effort in range(effort_count):
                pulse_score = np.empty(len(pulse_offsets))
                for offset, _ in enumerate(pulse_offsets):
                    prediction = pulse[pattern, effort, offset]
                    pulse_score[offset] = _difference_cost(
                        observed[beat, -1], prediction, weights[beat, -1],
                        noise[beat, -1], gains[-1]
                    )
                for shift_index, shift in enumerate(shifts):
                    best = np.inf
                    arrival = shift
                    for offset, total_offset in enumerate(pulse_offsets):
                        delay = total_offset - shift
                        if abs(delay) > 6.01:
                            continue
                        cost = pulse_score[offset] + .022 * delay * delay
                        if cost < best:
                            best = cost
                            arrival = total_offset
                    for width_index, width in enumerate(widths):
                        index = (effort * len(shifts) + shift_index) * len(widths) + width_index
                        score = .72 * best + 5.0 * width * width + .004 * shift * shift
                        for channel in range(channels - 1):
                            prediction = ecg[pattern, index, channel]
                            # At screening time, channel gain may still be unknown.
                            score += min(
                                _difference_cost(
                                    observed[beat, channel], prediction, weights[beat, channel],
                                    noise[beat, channel], gains[channel] * factor
                                )
                                for factor in (.86, 1., 1.16)
                            )
                        scores[beat, pattern, index] = score
                        arrivals[beat, pattern, index] = arrival - shift
    return scores, arrivals
PY
# record 63
python3 - <<'PY'
p='network/reconstruction.py'
s=open(p).read().replace('''                            score += min(
                                _difference_cost(
                                    observed[beat, channel], prediction, weights[beat, channel],
                                    noise[beat, channel], gains[channel] * factor
                                )
                                for factor in (.86, 1., 1.16)
                            )''','''                            channel_cost = np.inf
                            for factor in (.86, 1., 1.16):
                                cost = _difference_cost(
                                    observed[beat, channel], prediction, weights[beat, channel],
                                    noise[beat, channel], gains[channel] * factor
                                )
                                channel_cost = min(channel_cost, cost)
                            score += channel_cost''')
open(p,'w').write(s)
PY
cat >> network/reconstruction.py <<'PY'


@njit
def _loss(observed, predicted, weights, noise, gains, baseline, parameters):
    loss = 0.
    for channel in range(len(gains)):
        scale = 3 * noise[channel]
        for sample in range(200):
            if weights[channel, sample] == 0:
                continue
            residual = (
                observed[channel, sample] - gains[channel] * predicted[channel, sample]
                - baseline[channel, sample]
            )
            loss += 2.25 * weights[channel, sample] * math.log1p((residual / scale)**2)
    for coordinate in range(7):
        loss += (parameters[coordinate] / _SPREAD[coordinate])**2
    for channel in range(len(gains)):
        for term in range(len(_BASELINE_SPREAD)):
            offset = 7 + channel * len(_BASELINE_SPREAD) + term
            loss += (parameters[offset] / _BASELINE_SPREAD[term])**2
    return loss


@njit
def _evaluate(templates, optical, parameters):
    curve = _effort_curve(templates, parameters[0])
    values, derivatives = _predict(curve, parameters, optical)
    baseline = parameters[7:].reshape((len(optical), -1)) @ _BASELINE.T
    return values, derivatives, baseline


@njit
def _normal_equations(observed, predicted, derivatives, weights, noise, gains, baseline,
                      parameters, damping):
    size = len(parameters)
    n_baseline = len(_BASELINE_SPREAD)
    normal = np.zeros((size, size))
    rhs = np.zeros(size)
    design = np.empty((200, 7 + n_baseline))
    residuals = np.empty(200)
    for channel in range(len(gains)):
        for sample in range(200):
            residual = (
                observed[channel, sample] - gains[channel] * predicted[channel, sample]
                - baseline[channel, sample]
            )
            scale = noise[channel]
            weight = .5 / scale * math.sqrt(
                weights[channel, sample] / (1 + (residual / (3 * scale))**2)
            )
            residuals[sample] = weight * residual
            design[sample, :7] = (weight * gains[channel]) * derivatives[channel, sample]
            design[sample, 7:] = weight * _BASELINE[sample]
        cross = design.T @ design
        vector = design.T @ residuals
        start = 7 + channel * n_baseline
        end = start + n_baseline
        normal[:7, :7] += cross[:7, :7]
        normal[:7, start:end] = cross[:7, 7:]
        normal[start:end, :7] = cross[7:, :7]
        normal[start:end, start:end] = cross[7:, 7:]
        rhs[:7] += vector[:7]
        rhs[start:end] = vector[7:]
    for coordinate in range(size):
        spread = _SPREAD[coordinate] if coordinate < 7 else _BASELINE_SPREAD[(coordinate - 7) % n_baseline]
        precision = 1 / spread**2
        rhs[coordinate] -= precision * parameters[coordinate]
        normal[coordinate, coordinate] += precision + damping * (normal[coordinate, coordinate] + precision)
        if coordinate < 7:
            # Hold active bounds in place only if the score points outwards.
            outward = ((parameters[coordinate] <= _LOWER[coordinate] and rhs[coordinate] < 0)
                       or (parameters[coordinate] >= _UPPER[coordinate] and rhs[coordinate] > 0))
            if outward:
                normal[coordinate, :] = 0
                normal[:, coordinate] = 0
                normal[coordinate, coordinate] = 1
                rhs[coordinate] = 0
    return normal, rhs


@njit
def _fit(templates, optical, observed, weights, noise, gains, initial, iterations):
    parameters = initial.copy()
    predicted, derivatives, baseline = _evaluate(templates, optical, parameters)
    loss = _loss(observed, predicted, weights, noise, gains, baseline, parameters)
    damping = .015
    for _ in range(iterations):
        normal, rhs = _normal_equations(
            observed, predicted, derivatives, weights, noise, gains, baseline, parameters, damping
        )
        step = np.linalg.solve(normal, rhs)
        limit = max(1., abs(step[0]) / .42, abs(step[1]) / 3,
                    abs(step[2]) / .12, abs(step[3]) / 6, abs(step[4]) / 4)
        trial = parameters + step / limit
        for coordinate in range(7):
            trial[coordinate] = min(_UPPER[coordinate], max(_LOWER[coordinate], trial[coordinate]))
        next_predicted, next_derivatives, next_baseline = _evaluate(templates, optical, trial)
        next_loss = _loss(observed, next_predicted, weights, noise, gains, next_baseline, trial)
        improvement = loss - next_loss
        if improvement > 0:
            loss = next_loss
            parameters = trial
            predicted = next_predicted
            derivatives = next_derivatives
            baseline = next_baseline
            damping = max(.002, damping * .4)
            if improvement < .012:
                break
        else:
            damping *= 5
            if damping > 8:
                break
    return loss, parameters


def _initial_candidates(scores, arrivals, efforts, shifts, widths, count):
    # Preserve distinct hypotheses for both conduction patterns, even when
    # their pulse morphologies alone are hard to separate.
    beats = len(scores)
    starts = np.zeros((beats, 2, count, 7))
    for beat in range(beats):
        for pattern in range(2):
            chosen = []
            for index in np.argsort(scores[beat, pattern], kind="stable"):
                effort, shift, width = np.unravel_index(index, (len(efforts), len(shifts), len(widths)))
                start = np.array([efforts[effort], shifts[shift], widths[width],
                                  0., arrivals[beat, pattern, index], 0., 0.])
                if any(abs(start[0] - other[0]) < .49 and
                       abs(start[1] - other[1]) < 4.1 and
                       abs(start[2] - other[2]) < .24 for other in chosen):
                    continue
                starts[beat, pattern, len(chosen)] = start
                chosen.append(start)
                if len(chosen) == count:
                    break
    return starts


@njit
def _fit_all(templates, optical, observed, weights, noise, gains, starts, iterations):
    beats, patterns, count, _ = starts.shape
    size = 7 + len(gains) * len(_BASELINE_SPREAD)
    fitted = np.zeros((beats, patterns, count, size))
    losses = np.empty((beats, patterns, count))
    for beat in range(beats):
        for pattern in range(patterns):
            for index in range(count):
                initial = fitted[beat, pattern, index].copy()
                initial[:starts.shape[-1]] = starts[beat, pattern, index]
                loss, parameters = _fit(
                    templates[pattern], optical, observed[beat], weights[beat], noise[beat],
                    gains, initial, iterations
                )
                losses[beat, pattern, index] = loss
                fitted[beat, pattern, index] = parameters
    return losses, fitted


@njit
def _update_gains(templates, optical, observed, weights, noise, gains, loss, fitted):
    # Eliminate the baseline directions from the gain update. Otherwise the
    # fitted nuisance baseline can absorb a substantial part of pulse gain.
    numerator = (1 - gains) * 50
    denominator = np.full(len(gains), 50.)
    for beat in range(len(observed)):
        pattern = np.argmin(loss[beat])
        parameters = fitted[beat, pattern, 0]
        prediction, _, baseline = _evaluate(templates[pattern], optical, parameters)
        for channel in range(len(gains)):
            scale = noise[beat, channel]
            residual = observed[beat, channel] - gains[channel] * prediction[channel] - baseline[channel]
            effective = .25 / scale**2 * weights[beat, channel] / (1 + (residual / (3 * scale))**2)
            wb = effective.reshape((200, 1)) * _BASELINE
            normal = _BASELINE.T @ wb + np.diag(1 / _BASELINE_SPREAD**2)
            cross = wb.T @ prediction[channel]
            projected = prediction[channel] - _BASELINE @ np.linalg.solve(normal, cross)
            numerator[channel] += (effective * residual) @ projected
            denominator[channel] += (effective * prediction[channel]) @ projected
    return np.minimum(1.24, np.maximum(.76, gains + numerator / denominator))


def _best_per_pattern(loss, fitted):
    indices = loss.argmin(axis=2)[..., None]
    return (np.take_along_axis(loss, indices, axis=2)[..., 0],
            np.take_along_axis(fitted, indices[..., None], axis=2))


def _finish(signals):
    # A common per-sample limiter on the two independent limb voltages
    # preserves their geometry even if an extreme fitted sample exceeds 4 mV.
    limb = signals[:, :6]
    lead_i = limb[:, 0].copy()
    lead_ii = limb[:, 1].copy()
    limb[:, 2] = lead_ii - lead_i
    limb[:, 3] = -(lead_i + lead_ii) / 2
    limb[:, 4] = lead_i - lead_ii / 2
    limb[:, 5] = lead_ii - lead_i / 2
    limb *= 4 / np.maximum(4, np.max(np.abs(limb), axis=1, keepdims=True))
    np.clip(signals[:, 6:], -4, 4, out=signals[:, 6:])
    return signals


def reconstruct(wearable, ids, lost, calibration):
    if len(wearable) == 0 or not np.any(calibration):
        return np.zeros((len(wearable), 12, 200), dtype=np.float64)
    order = np.argsort(ids)
    ids = ids[order]
    wearable = np.ascontiguousarray(wearable[:, order], dtype=np.float64)
    lost = lost[:, order]
    optical = ids == 12

    templates = _prepare(calibration)
    received = np.ascontiguousarray(templates[:, :, ids])
    packets, weights, noise = _observations(wearable, lost, optical)
    features, feature_weights = _difference_features(wearable, packets, optical, True)
    efforts = np.linspace(-1, 1, 5)
    shifts = np.arange(-10., 11., 2.)
    widths = np.array([-.22, 0., .22])
    pulse_offsets = np.arange(-16., 17., 2.)
    ecg_bank, pulse_bank = _make_bank(received, optical, efforts, shifts, widths, pulse_offsets)
    ecg_features, _ = _difference_features(ecg_bank, np.ones_like(ecg_bank, dtype=bool), optical, False)
    pulse_features, _ = _difference_features(
        pulse_bank[..., None, :], np.ones_like(pulse_bank[..., None, :], dtype=bool),
        optical[-1:], False
    )
    pulse_features = np.ascontiguousarray(pulse_features[..., 0, :])
    gains = np.ones(len(ids))
    scores, arrivals = _screen(ecg_features, pulse_features, features, feature_weights,
                               noise, gains, shifts, widths, pulse_offsets)
    starts = _initial_candidates(scores, arrivals, efforts, shifts, widths, 3)
    loss, fitted = _fit_all(received, optical, wearable, weights, noise, gains, starts, 9)
    best_loss, best = _best_per_pattern(loss, fitted)
    for _ in range(2):
        gains = _update_gains(received, optical, wearable, weights, noise, gains, best_loss, best)
        loss, fitted = _fit_all(received, optical, wearable, weights, noise, gains, best, 8)
        best_loss, best = _best_per_pattern(loss, fitted)

    signals = np.empty((len(wearable), 12, 200))
    electrical = np.zeros(12, dtype=bool)
    for beat in range(len(wearable)):
        pattern = np.argmin(best_loss[beat])
        parameters = best[beat, pattern, 0]
        curve = _effort_curve(templates[pattern, :, :12].copy(), parameters[0])
        signals[beat], _ = _predict(curve, parameters, electrical)
    return _finish(signals)
PY
python3 - <<'PY'
p='network/model.py'
with open(p) as f:
    lines = f.readlines()
with open(p,'w') as f:
    f.writelines(lines[:35])
    f.write('''        from .reconstruction import reconstruct

        clean = reconstruct(wearable.detach().numpy(), ids.numpy(), lost.numpy(), calibration.numpy())
        return torch.from_numpy(clean)
''')
PY
# record 137
python3 - <<'PY'
p='network/model.py'
s=open(p).read().replace('from .reconstruction import reconstruct','from .reconstruction import reconstruct, compensate_readout').replace('        clean = reconstruct(wearable.detach().numpy(), ids.numpy(), lost.numpy(), calibration.numpy())','''        if torch.count_nonzero(calibration):
            wearable = compensate_readout(wearable, ids, lost, super().forward)
        clean = reconstruct(wearable.detach().numpy(), ids.numpy(), lost.numpy(), calibration.numpy())''')
open(p,'w').write(s)
PY
cat >> network/reconstruction.py <<'PY'


def compensate_readout(wearable, ids, lost, project):
    """Estimate systematic readout distortion through the frozen receiver."""
    from functools import lru_cache

    import torch

    from .backbone import encode

    receiver = _receiver()
    beats, channels, samples = wearable.shape
    patches = samples // 25
    keys = ids[None, :, None].expand(beats, channels, patches).reshape(-1)
    retained = (~lost).repeat_interleave(25, dim=-1)
    estimate = wearable
    for _ in range(2):
        simulated = estimate.masked_fill(~retained, 0)
        tokens = encode(receiver, simulated, ids, lost)
        readout = project(tokens.flatten(0, 2), keys).view_as(wearable)
        estimate = wearable + .75 * (simulated - readout).clamp(-.24, .24) * retained
    return estimate
PY
python3 - <<'PY'
p='network/reconstruction.py'
s=open(p).read().replace('import math\n','import math\nfrom functools import lru_cache\n')
s=s.replace('def compensate_readout(wearable, ids, lost, project):','''@lru_cache(maxsize=1)
def _receiver():
    from .backbone import load_receiver

    receiver, _ = load_receiver()
    return receiver


def compensate_readout(wearable, ids, lost, project):''').replace('    from functools import lru_cache\n\n    import torch\n\n','')
open(p,'w').write(s)
PY
# record 147
python3 - <<'PY'
p='network/reconstruction.py'
s=open(p).read()
a=s.index('def _prepare')
b=s.index('@njit\ndef _hermite',a)
s=s[:a]+'''def _t_component(calibration):
    """Use the falling T-wave flank to estimate its overlap with the ST segment."""
    late = calibration * _LATE
    for pattern in range(2):
        for effort in range(9):
            leads = calibration[pattern, effort, :12]
            energy = np.linalg.norm(leads, axis=0)
            peak = 118 + np.argmax(energy[118:177])
            end_mask = (_TIME >= peak - 2) & (_TIME < 195) & (energy > .10 * energy[peak])
            if end_mask.sum() < 12 or energy[peak] < 1e-6:
                continue
            relative = (_TIME - peak) / 20
            coeff = np.polynomial.polynomial.polyfit(
                relative[end_mask], np.log(energy[end_mask] / energy[peak]), 2
            )
            if coeff[2] > -.15 or coeff[2] < -7 or abs(coeff[1]) > 1.1:
                continue
            log_shape = np.polynomial.polynomial.polyval(relative, coeff)
            shape = np.exp(np.minimum(log_shape, .25))
            flank = leads[:, end_mask]
            amplitude = flank @ shape[end_mask] / np.sum(shape[end_mask]**2)
            component = amplitude[:, None] * shape
            relative_error = np.linalg.norm((component - leads)[:, end_mask]) / np.linalg.norm(flank)
            if relative_error > .20:
                continue
            mix = np.clip((_TIME - (peak - 18)) / 14, 0, 1)
            mix = mix**2 * (3 - 2 * mix)
            late[pattern, effort, :12] = (1 - mix) * component + mix * late[pattern, effort, :12]
    late[:, :, 12] = 0
    return late


def _prepare(calibration):
    late = _t_component(calibration)
    early = calibration - late
    pre_qrs = early[..., 45:50].mean(axis=-1, keepdims=True)
    post_qrs = early[..., 106:112].mean(axis=-1, keepdims=True)
    progress = np.clip((_TIME - 47) / 62, 0, 1)
    progress = progress**2 * (3 - 2 * progress)
    bridge = pre_qrs * (1 - progress) + post_qrs * progress
    start = np.clip((_TIME - 44) / 10, 0, 1)
    end = np.clip((113 - _TIME) / 13, 0, 1)
    gate = start**2 * (3 - 2 * start) * end**2 * (3 - 2 * end)
    qrs = (early - bridge) * gate
    qrs[:, :, 12] = 0
    parts = np.stack((early - qrs, late, qrs), axis=-2)
    time_slopes = _slopes(parts, -1)
    values = np.stack((parts, time_slopes), axis=-1)
    return np.ascontiguousarray(np.stack((values, _slopes(values, 1)), axis=-1))


'''+s[b:]
s=s.replace('curve = np.empty((channels, 2, 200, 2, 2))','curve = np.empty((channels, 3, 200, 2, 2))').replace('for part in range(2):','for part in range(3):')
a=s.index('@njit\ndef _qrs_time')
b=s.index('@njit\ndef _predict',a)
s=s[:a]+'''@njit
def _qrs_time(time, width):
    scale = 1 / (1 + width)
    relative = time - 70
    return 70 + relative * scale, scale, -relative * scale**2


'''+s[b:]
s=s.replace('early, slope, effort = _sample(curve[channel, 0], qrs_time)','''early, early_slope, effort = _sample(curve[channel, 0], time)
                qrs, qrs_slope, qrs_effort = _sample(curve[channel, 2], qrs_time)''')
s=s.replace('early + late)', 'early + late + qrs)').replace('(effort + late_effort)', '(effort + late_effort + qrs_effort)').replace('(slope * shift_gradient + late_slope)', '(early_slope + qrs_slope * shift_gradient + late_slope)').replace('amplitude * slope * width_gradient','amplitude * qrs_slope * width_gradient').replace('= early + late\n','= early + late + qrs\n')
s=s.replace('early, _, _ = _sample(curve[channel, 0], warped)','''early, _, _ = _sample(curve[channel, 0], time)
                            qrs, _, _ = _sample(curve[channel, 2], warped)''')
open(p,'w').write(s)
PY
# record 200
python3 - <<'PY'
p='network/reconstruction.py'
s=open(p).read()
a=s.index('@njit\ndef _update_gains')
b=s.index('def _best_per_pattern',a)
s=s[:a]+'''@njit
def _update_gains(templates, optical, observed, weights, noise, gains, loss, fitted):
    # Profile out beat parameters and baselines so a gain error cannot persist
    # by driving the per-beat amplitudes and efforts in the opposite direction.
    channels = len(gains)
    precision = 65.
    numerator = (1 - gains) * precision
    denominator = np.eye(channels) * precision
    n_baseline = len(_BASELINE_SPREAD)
    for beat in range(len(observed)):
        pattern = np.argmin(loss[beat])
        parameters = fitted[beat, pattern, 0]
        prediction, derivatives, baseline = _evaluate(templates[pattern], optical, parameters)
        normal, rhs = _normal_equations(
            observed[beat], prediction, derivatives, weights[beat], noise[beat],
            gains, baseline, parameters, .003
        )
        coupling = np.zeros((len(parameters), channels))
        for channel in range(channels):
            scale = noise[beat, channel]
            residual = observed[beat, channel] - gains[channel] * prediction[channel] - baseline[channel]
            effective = .25 / scale**2 * weights[beat, channel] / (1 + (residual / (3 * scale))**2)
            weighted_prediction = effective * prediction[channel]
            coupling[:7, channel] = gains[channel] * (derivatives[channel].T @ weighted_prediction)
            start = 7 + channel * n_baseline
            coupling[start:start + n_baseline, channel] = _BASELINE.T @ weighted_prediction
            numerator[channel] += residual @ weighted_prediction
            denominator[channel, channel] += prediction[channel] @ weighted_prediction
        for coordinate in range(7):
            # Match the active bounds in the beat's normal equations.
            if normal[coordinate, coordinate] == 1.:
                coupling[coordinate] = 0.
        profiled = np.linalg.solve(normal, coupling)
        numerator -= profiled.T @ rhs
        denominator -= coupling.T @ profiled
    update = np.linalg.solve(denominator, numerator)
    return np.minimum(1.23, np.maximum(.77, gains + np.minimum(.13, np.maximum(-.13, update))))


'''+s[b:]
open(p,'w').write(s)
PY
# record 230
python3 - <<'PY'
p='network/reconstruction.py'
s=open(p).read().replace('''# The first six fitted coordinates are effort, trigger offset, QRS width,
# repolarization offset, pulse offset and electrical amplitude, respectively.''','''# Fit effort, trigger offset, fractional QRS width, repolarization offset,
# pulse offset, electrical amplitude change and optical amplitude change.''')
s=s.replace('''    limb *= 4 / np.maximum(4, np.max(np.abs(limb), axis=1, keepdims=True))''','''    peak = np.max(np.abs(limb), axis=1, keepdims=True)
    limb *= np.nextafter(4., 0.) / np.maximum(np.nextafter(4., 0.), peak)''')
a=s.index('    signals = np.empty((len(wearable), 12, 200))')
b=s.index('\n\n@lru_cache',a)
s=s[:a]+'''    signals = np.empty((len(wearable), 12, 200))
    electrical = np.zeros(12, dtype=bool)
    output_templates = np.ascontiguousarray(templates[:, :, :12])
    for beat in range(len(wearable)):
        pattern = np.argmin(best_loss[beat])
        parameters = best[beat, pattern, 0]
        curve = _effort_curve(output_templates[pattern], parameters[0])
        signals[beat], _ = _predict(curve, parameters, electrical)

        other = 1 - pattern
        margin = best_loss[beat, other] - best_loss[beat, pattern]
        if margin < 7:
            # Carry both compatible conduction fits through to the voltage
            # estimate when the retained samples provide weak evidence.
            other_parameters = best[beat, other, 0]
            curve = _effort_curve(output_templates[other], other_parameters[0])
            alternative, _ = _predict(curve, other_parameters, electrical)
            blend = 1 / (1 + math.exp(.75 * margin))
            signals[beat] += blend * (alternative - signals[beat])
    return _finish(signals)
'''+s[b:]
open(p,'w').write(s)
PY
# record 271
python3 - <<'PY'
p='network/reconstruction.py'
s=open(p).read().replace('''    estimate = wearable
    for _ in range(2):''','''    estimate = wearable
    iterations = 3 if wearable.abs().amax() > 1.2 else 2
    for _ in range(iterations):''').replace('''.clamp(-.24, .24) * retained''','''.clamp(-.42, .42) * retained''')
open(p,'w').write(s)
PY
# record 296
python3 - <<'PY'
path='network/model.py'
s=open(path).read().replace('from .reconstruction import reconstruct, compensate_readout','from .reconstruction import compensate_readout, reconstruct').replace('if torch.count_nonzero(calibration):','if b and torch.count_nonzero(calibration):')
open(path,'w').write(s)
PY
