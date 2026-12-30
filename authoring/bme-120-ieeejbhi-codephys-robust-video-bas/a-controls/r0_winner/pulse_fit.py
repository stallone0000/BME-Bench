"""Choose a codec input using the measured pulse and the fixed readout."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits


class _ReadoutLoss:
    def __init__(self, pulse):
        self.pulse = pulse
        self.slope = np.diff(pulse)
        self.slope_power = max(np.mean(self.slope**2), 1e-5)
        self.starts = np.arange(7) * 30
        self.window = np.hanning(120)
        time = (np.arange(120) - 59.5) * (2 * np.pi / 1800)
        windows = pulse[self.starts[:, None] + np.arange(120)]
        spec = abs(np.fft.rfft((windows - windows.mean(axis=-1, keepdims=True))
                              * self.window, 18000))[:, 400:1801]**2
        index = spec.argmax(axis=1)
        row = np.arange(7)
        left = spec[row, np.maximum(index - 1, 0)]
        right = spec[row, np.minimum(index + 1, 1400)]
        center = spec[row, index]
        subbin = 0.5 * (right - left) / np.maximum(2 * center - left - right, 1e-9)
        self.frequency = (index + 400 + np.clip(subbin, -0.5, 0.5)) / 10
        angle = self.frequency[:, None] * time
        self.project = np.zeros((300, 42))
        for window, start in enumerate(self.starts):
            for derivative in range(3):
                for quadrature, function in enumerate((np.cos, np.sin)):
                    column = 14 * derivative + 2 * window + quadrature
                    vector = self.window * time**derivative * function(
                        angle[window] + derivative * np.pi / 2)
                    self.project[start:start + 120, column] = vector - vector.mean()

    def rate(self, wave):
        projections = (wave @ self.project).reshape(-1, 3, 7, 2)
        value, first, second = projections.transpose(1, 0, 2, 3)
        derivative = (first * value).sum(axis=-1)
        curvature = (first**2 + value * second).sum(axis=-1)
        error = derivative / np.maximum(-curvature, 0.05)
        return np.clip(self.frequency + error, 40, 180) - self.frequency

    def __call__(self, wave, code_error):
        difference = np.diff(wave, axis=-1)
        rate = abs(self.rate(wave))
        wave_error = ((wave - self.pulse)**2).mean(axis=-1)
        slope_error = ((difference - self.slope)**2).mean(axis=-1) / self.slope_power
        amplitude_peak = abs(wave).max(axis=-1)
        slope_peak = abs(difference).max(axis=-1)
        return (wave_error + 0.24 * slope_error + 0.17 * (rate**2).mean(axis=-1)
                + 0.25 * np.maximum(rate.max(axis=-1) - 0.22, 0)**2
                + 0.27 * code_error + 4.5 * np.maximum(code_error - 0.020, 0)
                + 10 * np.maximum(amplitude_peak - 2.36, 0)**2
                + 10 * np.maximum(slope_peak - 1.87, 0)**2
                + 1.5 * np.maximum(amplitude_peak - 2.395, 0)
                + 1.5 * np.maximum(slope_peak - 1.915, 0))


def _standardize(wave):
    wave = wave - wave.mean(axis=-1, keepdims=True)
    return wave / wave.std(axis=-1, keepdims=True).clip(1e-8)


def _decode(codec, labels):
    with torch.no_grad():
        decoded = codec.decoder(codec.codebook(torch.as_tensor(labels)).flatten(0, 1))
    return _standardize(decoded.numpy().astype(np.float64))


def _encoder_distance(codec, x):
    x = x - x.mean()
    x = x / x.square().mean().sqrt().clamp_min(1e-8)
    features = codec.encoder(x[None])
    book = codec.codebook.weight
    return book.square().sum(dim=1) - 2 * features @ book.T


def _search(codec, labels, base_labels, distance, objective, rounds, book_dist):
    labels = labels.copy()
    position = np.arange(len(labels))
    code_cost = book_dist[base_labels] / len(labels)
    # Consider nearby encoder decisions and nearby code vectors. A more
    # distant encoder decision can still be reachable after input adjustment.
    priorities = (distance - distance.min(axis=1, keepdims=True)) + 5 * book_dist[base_labels]
    candidates = np.argsort(priorities, axis=1, kind="stable")[:, :13]
    positions = np.repeat(position, candidates.shape[1])
    choices = candidates.ravel()
    state_cost = code_cost[position, labels].sum()
    best = objective(_decode(codec, labels[None]), state_cost)[0]
    for _ in range(rounds):
        alternative_cost = state_cost + (code_cost[positions, choices]
                                         - code_cost[positions, labels[positions]])
        valid = (choices != labels[positions]) & (alternative_cost < 0.035)
        selected = np.flatnonzero(valid)
        if not selected.size:
            break
        scores = np.full(len(valid), np.inf)
        for batch in np.array_split(selected, (len(selected) + 191) // 192):
            proposed = np.broadcast_to(labels, (len(batch), len(labels))).copy()
            proposed[np.arange(len(batch)), positions[batch]] = choices[batch]
            waves = _decode(codec, proposed)
            scores[batch] = objective(waves, alternative_cost[batch])
        move = scores.argmin()
        if scores[move] < best - 1e-6:
            labels[positions[move]] = choices[move]
            best = scores[move]
            state_cost = alternative_cost[move]
            continue
        # Two code changes can improve different parts of the waveform while
        # cancelling their effect on an overlapping rate window.
        top = np.argsort(scores, kind="stable")[:27]
        first, second = np.triu_indices(len(top), k=1)
        a, b = top[first], top[second]
        combined_cost = alternative_cost[a] + alternative_cost[b] - state_cost
        usable = (positions[a] != positions[b]) & (combined_cost < 0.035)
        a, b, combined_cost = a[usable], b[usable], combined_cost[usable]
        if not a.size:
            break
        proposed = np.broadcast_to(labels, (len(a), len(labels))).copy()
        proposed[np.arange(len(a)), positions[a]] = choices[a]
        proposed[np.arange(len(b)), positions[b]] = choices[b]
        pair_scores = objective(_decode(codec, proposed), combined_cost)
        pair = pair_scores.argmin()
        if pair_scores[pair] >= best - 1e-6:
            break
        labels = proposed[pair]
        best = pair_scores[pair]
        state_cost = combined_cost[pair]
    return labels


def _realize(codec, desired, start, reference, best_labels, objective, book_dist):
    target = torch.as_tensor(desired)
    original = torch.as_tensor(reference, dtype=torch.float32)
    x = torch.tensor(start, dtype=torch.float32, requires_grad=True)
    adam = torch.optim.Adam([x], lr=0.021)
    best_input = np.array(start, dtype=np.float64, copy=True)
    weights = book_dist[best_labels]
    indices = np.arange(len(best_labels))
    with torch.no_grad():
        best_indices = _encoder_distance(codec, x).argmin(dim=1).numpy()
    best_cost = objective(_decode(codec, best_indices[None]),
                          weights[indices, best_indices].mean())[0]
    for iteration in range(130):
        adam.zero_grad(set_to_none=True)
        distance = _encoder_distance(codec, x)
        actual = distance.detach().argmin(dim=1).numpy()
        if iteration % 5 == 0 or np.array_equal(actual, desired):
            cost = objective(_decode(codec, actual[None]), weights[indices, actual].mean())[0]
            if cost < best_cost:
                best_cost = cost
                best_input = x.detach().numpy().astype(np.float64)
                best_indices = actual
            if np.array_equal(actual, desired):
                break
        selected = distance.gather(1, target[:, None])
        other = distance.scatter(1, target[:, None], float("inf")).min(dim=1).values
        margin = (selected[:, 0] - other + 0.04).clamp_min(0)
        loss = (margin + 0.25 * margin.square()).mean() + 0.20 * (x - original).square().mean()
        loss.backward()
        adam.step()
        if iteration in (55, 95):
            adam.param_groups[0]["lr"] *= 0.55
    return best_input, best_indices, best_cost


def estimate(codec, traces, gain):
    pulse = _standardize(traces[:, gain == 0].mean(axis=1))
    if pulse.std() < 1e-6:
        pulse = np.sin(np.arange(300, dtype=float) * (2 * np.pi / 30))
    with (
        threadpool_limits(limits=1, user_api="blas"),
        torch.inference_mode(False),
        torch.enable_grad(),
    ):
        return _estimate(codec, pulse)


def _estimate(codec, pulse):
    objective = _ReadoutLoss(pulse)
    code = codec.codebook.weight.detach().numpy().astype(np.float64)
    book_dist = ((code[:, None] - code[None])**2).mean(axis=-1) / code.std()**2
    with torch.no_grad():
        distance = _encoder_distance(codec, torch.as_tensor(pulse, dtype=torch.float32)).numpy()
    base = distance.argmin(axis=-1)
    desired = _search(codec, base, base, distance, objective, 21, book_dist)
    if np.array_equal(base, desired):
        return pulse
    result, actual, _ = _realize(codec, desired, pulse, pulse, base, objective, book_dist)
    if not np.array_equal(actual, desired):
        with torch.no_grad():
            distance = _encoder_distance(codec, torch.as_tensor(result, dtype=torch.float32)).numpy()
        desired = _search(codec, actual, base, distance, objective, 6, book_dist)
        if not np.array_equal(actual, desired):
            result, _, _ = _realize(codec, desired, result, pulse, base, objective, book_dist)
    return result
