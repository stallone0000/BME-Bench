set -eu
python3 - <<'PY'
from pathlib import Path
p=Path('encoder.py')
s=p.read_bytes()
Path('encoder_original').write_bytes(s)
p.write_bytes(s.replace(b'        raise NotImplementedError("Implement joint reconstruction here")',b'''        from assay import profiles
        from spatial_reconstruction import reconstruct

        a, r = profiles(self, batch["panel"])
        return reconstruct(batch, a, r)'''))
PY
cat > spatial_reconstruction.py <<'PY'
"""Likelihoods and spatial inference for the four count acquisitions."""

from itertools import combinations

import numpy as np
from scipy.special import expit, logit, logsumexp, softmax


PAIRS = tuple(combinations(range(4), 2))


def unit(x):
    return x / x.sum(axis=-1, keepdims=True)


def frame_geometry(h):
    """Native pixel indices on a common grid with a one-site margin."""
    side = h + 2
    pixels = np.arange(h * h).reshape(h, h)
    frames = np.full((72, side, side), h * h, dtype=np.intp)
    for code in range(72):
        turn, step = divmod(code, 9)
        y, x = divmod(step, 3)
        oriented = np.rot90(pixels[:, ::-1] if turn >= 4 else pixels, turn % 4)
        frames[code, y:y+h, x:x+h] = oriented
    return frames.reshape(72, -1)


def overlap_index(left, right, sites):
    """Compress transforms yielding the same list of overlapping pixel pairs."""
    pair_ids = left[:, None, :] * sites + right[None, :, :]
    valid = (left[:, None, :] < sites) & (right[None, :, :] < sites)
    pair_ids = np.where(valid, pair_ids, sites * sites)
    pair_ids.sort(axis=-1)
    shape = pair_ids.shape[:2]
    keys, inverse = np.unique(pair_ids.reshape(-1, pair_ids.shape[-1]), axis=0,
                              return_inverse=True)
    return keys[:, :sites], inverse.reshape(shape)


def depth_features(counts):
    depth = np.stack([np.sqrt(x.sum(-1) + 0.5) for x in counts], axis=1)
    depth -= depth.mean(-1, keepdims=True)
    variance = np.mean(depth ** 2, axis=-1, keepdims=True)
    scale = np.sqrt(0.65 * variance + 0.35 * np.median(variance, axis=0) + 0.08)
    return np.clip(depth / scale, -3.2, 3.2).astype(np.float32)


class Acquisition:
    """Multinomial state evidence with regularized feature efficiency estimates."""

    def __init__(self, counts, profile):
        self.counts = counts.astype(np.float32)
        self.profile = profile.astype(np.float32)
        self.totals = self.counts.sum(axis=-1)
        self.observed = self.counts.sum(axis=1)
        self.global_gain = np.zeros(profile.shape[1], dtype=np.float32)
        self.field_gain = np.zeros_like(self.observed)

    def probabilities(self):
        gain = np.exp(self.global_gain + self.field_gain)
        return unit(self.profile[None] * gain[:, None])

    def likelihood(self, k):
        likelihood = self.counts @ np.log(self.probabilities()).transpose(0, 2, 1)
        return likelihood - likelihood.max(-1, keepdims=True)

    def fit(self, states, steps=4):
        exposure = (self.totals[:, None, :] @ states).transpose(0, 2, 1)
        predicted = (exposure * self.probabilities()).sum(axis=1)
        residual = self.observed - predicted
        # Estimate the feature-to-feature dispersion across fields, beyond
        # counting noise. Keep the estimate conservative for sparse features.
        mass = predicted.sum()
        centered = residual - predicted * (
            residual.sum(axis=0) / (predicted.sum(axis=0) + 1)
        )
        variance = ((centered ** 2).sum() - mass) / (np.square(predicted).sum() + 1)
        current = np.mean(self.field_gain ** 2)
        variance = np.clip(0.07 + max(0.0, variance) + 1.7 * current, 0.08, 0.75)
        precision = 1.0 / variance
        global_precision = 38.0
        for _ in range(steps):
            predicted = (exposure * self.probabilities()).sum(axis=1)
            residual = self.observed - predicted
            self.global_gain += 0.65 * (
                (residual - precision * self.field_gain).sum(axis=0)
                - global_precision * self.global_gain
            ) / (predicted.sum(axis=0) + global_precision + 1)
            self.global_gain -= self.global_gain.mean()
            np.clip(self.global_gain, -1.4, 1.4, out=self.global_gain)
            predicted = (exposure * self.probabilities()).sum(axis=1)
            self.field_gain += 0.65 * (
                self.observed - predicted - precision * self.field_gain
            ) / (predicted + precision + 1)
            self.field_gain -= self.field_gain.mean(axis=-1, keepdims=True)
            np.clip(self.field_gain, -1.8, 1.8, out=self.field_gain)


def neighbor_average(q, h):
    grid = q.reshape(-1, h, h, q.shape[-1])
    neighbors = np.zeros_like(grid)
    degree = np.zeros((h, h), dtype=np.float32)
    neighbors[:, 1:] += grid[:, :-1]
    neighbors[:, :-1] += grid[:, 1:]
    neighbors[:, :, 1:] += grid[:, :, :-1]
    neighbors[:, :, :-1] += grid[:, :, 1:]
    degree[1:] += 1
    degree[:-1] += 1
    degree[:, 1:] += 1
    degree[:, :-1] += 1
    return (neighbors / np.maximum(degree, 1)[..., None]).reshape(q.shape)


def pose_tables(logs, prior, depth, correlations, geometry, h):
    probabilities = [softmax(l + np.log(prior), axis=-1) for l in logs]
    nearby = [neighbor_average(q, h) for q in probabilities]
    weighted = [q / prior for q in probabilities]
    weighted_nearby = [q / prior for q in nearby]
    tables, depth_tables = [], []
    n, _, sites = depth.shape
    for pair, (i, j) in enumerate(PAIRS):
        r = correlations[pair]
        x, y = depth[:, i, :, None], depth[:, j, None, :]
        depth_score = (-0.5 * np.log1p(-r * r)
                       + (r * x * y - 0.5 * r * r * (x*x + y*y)) / (1 - r*r))
        # A broad component allows large assay-specific losses at a shared site.
        depth_score = np.logaddexp(np.log(0.18), np.log(0.82) + depth_score)
        state_score = np.log(np.maximum(
            weighted[i] @ probabilities[j].transpose(0, 2, 1), 1.e-7))
        if h > 1:
            neighboring = 0.5 * (
                weighted_nearby[i] @ probabilities[j].transpose(0, 2, 1)
                + weighted[i] @ nearby[j].transpose(0, 2, 1))
            state_score += 0.55 * np.log(0.50 + 0.50 * neighboring)
        keys, inverse = geometry[0 if i == 0 else 1]

        def aggregate(score):
            flat = np.pad(score.reshape(n, sites * sites), ((0, 0), (0, 1)))
            return flat[:, keys].sum(-1)[:, inverse]

        depths = aggregate(depth_score)
        depth_tables.append(depths)
        tables.append(aggregate(state_score) + 0.83 * depths)
    return tables, depth_tables


def best_combinations(tables, limit):
    n = tables[0].shape[0]
    poses = np.empty((n, limit, 3), dtype=np.intp)
    for field in range(n):
        a, b, c, ab, ac, bc = (t[field] for t in tables)
        scores = (a.reshape(72, 1, 1) + b.reshape(1, 72, 1)
                  + c.reshape(1, 1, 72) + ab[:, :, None]
                  + ac[:, None, :] + bc[None, :, :])
        flat = scores.ravel()
        top = np.argpartition(flat, -limit)[-limit:]
        top = top[np.lexsort((top, -flat[top]))]
        poses[field] = np.stack(np.unravel_index(top, scores.shape), axis=-1)
    return poses


def depth_total(tables, candidates):
    fields = np.arange(candidates.shape[0])[:, None]
    a, b, c = candidates.transpose(2, 0, 1)
    return (tables[0][fields, 0, a] + tables[1][fields, 0, b]
            + tables[2][fields, 0, c] + tables[3][fields, a, b]
            + tables[4][fields, a, c] + tables[5][fields, b, c])


def fuse(logs, prior, frames, candidates):
    """Sum normalized log likelihoods, retaining all native observations."""
    fields = np.arange(candidates.shape[0])[:, None, None]
    normalized = [l - logsumexp(l + np.log(prior), axis=-1, keepdims=True)
                  for l in logs]
    padded = [np.pad(l, ((0, 0), (0, 1), (0, 0))) for l in normalized]
    result = padded[0][:, None, frames[4]].copy()
    result = result + padded[1][fields, frames[candidates[..., 0]]]
    result += padded[2][fields, frames[candidates[..., 1]]]
    result += padded[3][fields, frames[candidates[..., 2]]]
    return result


def spatial(log_unary, side, beta, steps, calculate_edges=False):
    """Sum-product on a rectangular Potts graph, with a Bethe evidence score."""
    n, sites, k = log_unary.shape
    shape = (n, side, side, k)
    offsets = log_unary.max(axis=-1, keepdims=True)
    unary = np.exp(log_unary - offsets).reshape(shape)
    messages = np.ones((4,) + shape, dtype=np.float32)
    weights = np.expm1(np.asarray(beta, dtype=np.float32))
    base = 1 + weights / k
    for _ in range(steps):
        belief = unary * np.prod(messages, axis=0)
        down = unit(belief[:, :-1] / messages[1, :, :-1])
        up = unit(belief[:, 1:] / messages[0, :, 1:])
        right = unit(belief[:, :, :-1] / messages[3, :, :, :-1])
        left = unit(belief[:, :, 1:] / messages[2, :, :, 1:])
        messages[0, :, 1:] = 0.18 * messages[0, :, 1:] + (0.82 / base[0]) * (1 + weights[0] * down)
        messages[1, :, :-1] = 0.18 * messages[1, :, :-1] + (0.82 / base[0]) * (1 + weights[0] * up)
        messages[2, :, :, 1:] = 0.18 * messages[2, :, :, 1:] + (0.82 / base[1]) * (1 + weights[1] * right)
        messages[3, :, :, :-1] = 0.18 * messages[3, :, :, :-1] + (0.82 / base[1]) * (1 + weights[1] * left)
    belief = unary * np.prod(messages, axis=0)
    normalizer = belief.sum(axis=-1, keepdims=True)
    probability = belief / normalizer
    down = unit(probability[:, :-1] / messages[1, :, :-1])
    up = unit(probability[:, 1:] / messages[0, :, 1:])
    right = unit(probability[:, :, :-1] / messages[3, :, :, :-1])
    left = unit(probability[:, :, 1:] / messages[2, :, :, 1:])
    same_y = (down * up).sum(-1)
    same_x = (right * left).sum(-1)
    norm_y = 1 + weights[0] * same_y
    norm_x = 1 + weights[1] * same_x
    evidence = ((np.log(normalizer).sum(axis=(1, 2, 3)) + offsets.sum(axis=(1, 2)))
                - np.log(norm_y / base[0]).sum(axis=(1, 2))
                - np.log(norm_x / base[1]).sum(axis=(1, 2)))
    edges = None
    if calculate_edges:
        edges = np.zeros((n, side, side, 2), dtype=np.float32)
        edges[:, :-1, :, 0] = (1 - same_y) / norm_y
        edges[:, :, :-1, 1] = (1 - same_x) / norm_x
    return probability.reshape(n, sites, k), edges, evidence
PY
cat >> spatial_reconstruction.py <<'PY'


def select(values, indices):
    return values[np.arange(len(values))[:, None], indices]


def estimate_frames(logs, prior, depth, correlations, frames, geometry, side, beta,
                    shortlist, spatial_limit):
    tables, depths = pose_tables(logs, prior, depth, correlations, geometry, side - 2)
    candidates = best_combinations(tables, shortlist)
    short_poses, short_scores, short_unary = [], [], []
    for lo in range(0, len(candidates), 24):
        sl = slice(lo, lo + 24)
        poses = candidates[sl]
        cropped_depths = [d[sl] for d in depths]
        depth_score = 0.83 * depth_total(cropped_depths, poses)
        joint = fuse([l[sl] for l in logs], prior, frames, poses)
        exact = logsumexp(joint + np.log(prior), axis=-1).sum(axis=-1) + depth_score
        order = np.argsort(-exact, axis=1, kind="stable")[:, :spatial_limit]
        short_poses.append(select(poses, order))
        short_scores.append(select(depth_score, order))
        short_unary.append(select(joint, order))
    poses = np.concatenate(short_poses)
    scores = np.concatenate(short_scores)
    unary = np.concatenate(short_unary)
    k = len(prior)
    _, _, structure = spatial(
        unary.reshape(-1, side * side, k) + np.log(prior), side, beta, 8
    )
    weights = softmax((scores + structure.reshape(scores.shape)) / 1.25, axis=-1)
    return poses, weights, unary


def posterior(poses, weights, unary, frames, prior, side, beta, field_prior=None):
    n, hypotheses, sites, k = unary.shape
    if field_prior is None:
        field_prior = prior
    native = [np.zeros((n, (side - 2) ** 2, k), dtype=np.float32) for _ in range(4)]
    anchor = np.zeros((n, side, side, k), dtype=np.float32)
    boundaries = np.zeros((n, side, side, 2), dtype=np.float32)
    inverse = np.argsort(frames, axis=-1)[:, :(side - 2) ** 2]
    for lo in range(0, n, 24):
        sl = slice(lo, lo + 24)
        field_log = np.log(field_prior if field_prior.ndim == 1 else field_prior[sl, None, None])
        log_unary = unary[sl] + field_log
        p, e, _ = spatial(log_unary.reshape(-1, sites, k), side, beta, 14, True)
        fields = len(log_unary)
        p = p.reshape(fields, hypotheses, sites, k)
        w = weights[sl, :, None, None]
        anchor[sl] = (p * w).sum(axis=1).reshape(fields, side, side, k)
        e = e.reshape(fields, hypotheses, side, side, 2)
        boundaries[sl] = (e * w[..., None]).sum(axis=1)
        native[0][sl] = (p[:, :, inverse[4]] * w).sum(axis=1)
        for round_index in range(3):
            idx = inverse[poses[sl, :, round_index]]
            gathered = np.take_along_axis(p, idx[..., None], axis=2)
            native[round_index + 1][sl] = (gathered * w).sum(axis=1)
    return anchor, boundaries, native


def estimate_correlations(depth, frames, poses, weights, prior):
    n, _, sites = depth.shape
    padded = np.pad(depth, ((0, 0), (0, 0), (0, 1)))
    fields = np.arange(n)[:, None, None]
    registered = [padded[:, 0, frames[4]][:, None]]
    support = [frames[4][None, None] < sites]
    for j in range(3):
        idx = frames[poses[..., j]]
        registered.append(padded[fields, j + 1, idx])
        support.append(idx < sites)
    result = []
    # Concentrate this update on fields with a resolved joint registration.
    confidence = np.maximum(weights.max(axis=1) - 0.27, 0) ** 1.5
    for m, (i, j) in enumerate(PAIRS):
        x, y = registered[i], registered[j]
        w = (support[i] & support[j]) * (weights * confidence[:, None])[..., None]
        norm = w.sum() + 1.e-6
        x = x - (w * x).sum() / norm
        y = y - (w * y).sum() / norm
        regularizer = max(15., 0.09 * norm)
        r = ((w * x * y).sum() + prior[m] * regularizer)
        r /= np.sqrt((w * x*x).sum() * (w * y*y).sum()) + regularizer
        result.append(np.clip(r, 0.045, 0.79))
    return np.asarray(result, dtype=np.float32)


def population_prior(probabilities):
    k = probabilities[0].shape[-1]
    empirical = np.mean([p.mean(axis=(0, 1)) for p in probabilities], axis=0)
    return (0.78 * empirical + 0.22 / k).astype(np.float32)


def choose_spatial_strength(unary, weights, prior, side):
    """Select coupling by predicting withheld checkerboard subsets of sites."""
    n, _, sites, k = unary.shape
    top = weights.argmax(axis=-1)
    ordered = np.argsort(-weights.max(axis=-1), kind="stable")[:96]
    joint = unary[ordered, top[ordered]]
    confidence = 0.25 + 0.75 * weights[ordered, top[ordered]]
    rr, cc = np.indices((side, side))
    anchor = ((rr > 0) & (rr < side - 1) & (cc > 0) & (cc < side - 1)).ravel()
    parity = (2 * (rr % 2) + cc % 2).ravel()
    group = (np.arange(len(joint)) % 4)[:, None]
    mask = anchor[None] & (parity[None] == group)
    training = np.log(prior) + np.where(mask[..., None], 0., joint)
    observed = np.exp(joint - joint.max(-1, keepdims=True))
    scale = np.log1p(np.sqrt(k)) / np.log(5)
    levels = scale * np.array([0.55, 0.95, 1.25, 1.50, 1.72, 1.92, 2.14, 2.38])
    scores = []
    for level in levels:
        p, _, _ = spatial(training, side, (level, level), 12)
        prediction = np.log((p * observed).sum(axis=-1) + 1.e-25)
        scores.append((prediction * mask * confidence[:, None]).sum() /
                      max(1., (mask * confidence[:, None]).sum()))
    # Averaging neighboring levels reduces sensitivity to the held-out pattern.
    selection = softmax(np.asarray(scores) / 0.013 - 0.10 * (levels / scale - 1.5)**2)
    best = float(selection @ levels)
    directional = []
    for axis in range(2):
        axis_scores = []
        for offset in (-0.23, 0., 0.23):
            beta = np.full(2, best)
            beta[axis] = max(0.0, best + offset * scale)
            p, _, _ = spatial(training, side, beta, 11)
            prediction = np.log((p * observed).sum(axis=-1) + 1.e-25)
            axis_scores.append((prediction * mask * confidence[:, None]).sum() /
                               max(1., (mask * confidence[:, None]).sum()))
        adjustment = softmax(np.asarray(axis_scores) / 0.009) @ np.array([-0.23, 0., 0.23])
        directional.append(best + scale * adjustment)
    return tuple(directional)


def boundary_output(edges):
    """Choose the probability thresholding scale for the two classwise losses."""
    h = edges.shape[1]
    output = np.zeros_like(edges)
    if h < 2:
        return output
    risks = np.concatenate((edges[:, :-1, :, 0].ravel(), edges[:, :, :-1, 1].ravel()))
    risks = np.clip(risks.astype(np.float64), 1.e-6, 1 - 1.e-6)
    odds = logit(risks)
    lower, upper = -6., 6.
    for _ in range(25):
        offset = (lower + upper) / 2
        adjusted = expit(odds + offset)
        miss = np.average((1 - adjusted)**2, weights=risks)
        false = np.average(adjusted**2, weights=1 - risks)
        if miss / 0.144 > false / 0.278:
            lower = offset
        else:
            upper = offset
    adjusted = expit(odds + (lower + upper) / 2)
    size = adjusted.size // 2
    output[:, :-1, :, 0] = adjusted[:size].reshape(-1, h - 1, h)
    output[:, :, :-1, 1] = adjusted[size:].reshape(-1, h, h - 1)
    return output


def reconstruct(batch, atac_profile, rna_profile):
    n, h, _, peaks = batch["atac"].shape
    sites = h * h
    side = h + 2
    k = len(atac_profile)
    ambient = batch["ambient"]
    counts = [batch["atac"].reshape(n, sites, peaks)]
    profiles = [(1 - ambient) * atac_profile + ambient * batch["blank_a"]]
    for j, columns in enumerate(batch["measured"]):
        counts.append(batch["rna"][:, j].reshape(n, sites, -1))
        profiles.append((1 - ambient) * unit(rna_profile[:, columns])
                        + ambient * batch["blank_r"][j])
    assays = [Acquisition(x, p) for x, p in zip(counts, profiles)]
    frames = frame_geometry(h)
    geometry = (overlap_index(frames[4:5], frames, sites),
                overlap_index(frames, frames, sites))
    depth = depth_features(counts)
    prior = np.full(k, 1 / k, dtype=np.float32)
    logs = [assay.likelihood(k) for assay in assays]
    for _ in range(2):
        initial = [softmax(l + np.log(prior), axis=-1) for l in logs]
        prior = population_prior(initial)
        for assay, p in zip(assays, initial):
            assay.fit(p, steps=2)
        logs = [assay.likelihood(k) for assay in assays]

    correlation = np.array([0.35] * 3 + [0.42] * 3, dtype=np.float32)
    initial_beta = 1.55 * np.log1p(np.sqrt(k)) / np.log(5)
    beta = (initial_beta, initial_beta)
    poses, weights, unary = estimate_frames(
        logs, prior, depth, correlation, frames, geometry, side, beta, 54, 10
    )
    beta = choose_spatial_strength(unary, weights, prior, side)
    _, _, native = posterior(poses, weights, unary, frames, prior, side, beta)
    correlation = estimate_correlations(depth, frames, poses, weights, correlation)
    prior = population_prior(native)
    for assay, p in zip(assays, native):
        assay.fit(p, steps=5)
    logs = [assay.likelihood(k) for assay in assays]

    poses, weights, unary = estimate_frames(
        logs, prior, depth, correlation, frames, geometry, side, beta, 68, 14
    )
    grid, _, _ = posterior(poses, weights, unary, frames, prior, side, beta)
    field_share = grid[:, 1:-1, 1:-1].mean(axis=(1, 2))
    field_prior = unit(prior * (0.6 + 0.4 * field_share / prior)**0.65)
    p, edges, _ = posterior(poses, weights, unary, frames, prior, side, beta, field_prior)
    p = unit(p[:, 1:-1, 1:-1])
    e = boundary_output(edges[:, 1:-1, 1:-1])
    pose = np.zeros((n, 3), dtype=np.int64)
    for i in range(n):
        for j in range(3):
            pose[i, j] = np.bincount(poses[i, :, j], weights[i], minlength=72).argmax()
    return p, e, pose
PY
python3 - <<'PY'
from pathlib import Path
p=Path('spatial_reconstruction.py')
s=p.read_text().replace('def likelihood(self, k):','def likelihood(self):').replace('assay.likelihood(k)','assay.likelihood()')
s=s.replace('def spatial(log_unary, side, beta, steps, calculate_edges=False):','''def spatial(log_unary, side, beta, steps, calculate_edges=False, *, prior=None, isolated=0.):
    if isolated:
        # An isolated cell can have a state independent of its underlying domain.
        log_rate = log_unary - np.log(prior)
        log_average = logsumexp(log_unary, axis=-1, keepdims=True)
        log_domain = np.logaddexp(np.log1p(-isolated) + log_rate,
                                 np.log(isolated) + log_average).astype(np.float32)
        tracks_domain = np.exp(np.log1p(-isolated) + log_rate - log_domain)
        tracks_domain = tracks_domain.reshape(-1, side, side, log_unary.shape[-1])
        independent = np.exp(log_unary - log_average).reshape(tracks_domain.shape)
        log_unary = log_domain + np.log(prior)''')
s=s.replace('    """Sum-product on a rectangular Potts graph, with a Bethe evidence score."""\n','')
s=s.replace('    if isolated:\n        # An isolated', '    """Sum-product on a rectangular Potts graph, with a Bethe evidence score."""\n    if isolated:\n        # An isolated',1)
s=s.replace('''    if calculate_edges:
        edges = np.zeros((n, side, side, 2), dtype=np.float32)
        edges[:, :-1, :, 0] = (1 - same_y) / norm_y
        edges[:, :, :-1, 1] = (1 - same_x) / norm_x
    return probability.reshape(n, sites, k), edges, evidence''','''    if calculate_edges:
        edges = np.zeros((n, side, side, 2), dtype=np.float32)
        if isolated:
            edges[:, :-1, :, 0] = 1 - true_agreement(
                down, up, tracks_domain[:, :-1], tracks_domain[:, 1:],
                independent[:, :-1], independent[:, 1:], weights[0], norm_y
            )
            edges[:, :, :-1, 1] = 1 - true_agreement(
                right, left, tracks_domain[:, :, :-1], tracks_domain[:, :, 1:],
                independent[:, :, :-1], independent[:, :, 1:], weights[1], norm_x
            )
        else:
            edges[:, :-1, :, 0] = (1 - same_y) / norm_y
            edges[:, :, :-1, 1] = (1 - same_x) / norm_x
    if isolated:
        probability = cell_marginal(probability, tracks_domain, independent)
    return probability.reshape(n, sites, k), edges, evidence


def cell_marginal(domain, tracks_domain, independent):
    matching = domain * tracks_domain
    return matching + (domain * (1 - tracks_domain)).sum(-1, keepdims=True) * independent


def true_agreement(x, y, tx, ty, ux, uy, coupling, normalizer):
    independent = (cell_marginal(x, tx, ux) * cell_marginal(y, ty, uy)).sum(-1)
    background_match = (ux * uy).sum(-1, keepdims=True)
    shared = (tx * ty + tx * (1 - ty) * uy + ty * (1 - tx) * ux
              + (1 - tx) * (1 - ty) * background_match)
    return (independent + coupling * (x * y * shared).sum(-1)) / normalizer''')
s=s.replace('shortlist, spatial_limit):','shortlist, spatial_limit, isolated):')
s=s.replace('unary.reshape(-1, side * side, k) + np.log(prior), side, beta, 8','unary.reshape(-1, side * side, k) + np.log(prior), side, beta, 8,\n        prior=prior, isolated=isolated')
s=s.replace('frames, prior, side, beta, field_prior=None):','frames, prior, side, beta, isolated, field_prior=None):')
s=s.replace('''        p, e, _ = spatial(log_unary.reshape(-1, sites, k), side, beta, 14, True)''','''        domain_prior = (field_prior if field_prior.ndim == 1 else
                        np.repeat(field_prior[sl], hypotheses, axis=0)[:, None, :])
        p, e, _ = spatial(log_unary.reshape(-1, sites, k), side, beta, 14, True,
                          prior=domain_prior, isolated=isolated)''')
start=s.index('    levels = scale *',s.index('def choose_spatial_strength'))
end=s.index('\n\ndef boundary_output',start)
s=s[:start]+'''    levels = scale * np.array([0.65, 1.05, 1.35, 1.60, 1.82, 2.02, 2.23, 2.48])
    score_weight = mask * confidence[:, None]
    score_weight /= max(1., score_weight.sum())

    def predictive_score(beta, isolated):
        p, _, _ = spatial(training, side, beta, 12, prior=prior, isolated=isolated)
        prediction = np.log((p * observed).sum(axis=-1) + 1.e-25)
        return (prediction * score_weight).sum()

    scores = [predictive_score((level, level), 0.065) for level in levels]
    # Averaging neighboring levels reduces sensitivity to the held-out pattern.
    selection = softmax(np.asarray(scores) / 0.013 - 0.10 * (levels / scale - 1.6)**2)
    best = float(selection @ levels)
    rates = np.array([0.01, 0.045, 0.085, 0.135, 0.20])
    rate_scores = [predictive_score((best, best), rate) for rate in rates]
    isolated = float(softmax(np.asarray(rate_scores) / 0.009
                             - 0.2 * ((rates - 0.065) / 0.08)**2) @ rates)
    directional = []
    offsets = np.array([-0.34, 0., 0.34]) * scale
    for axis in range(2):
        axis_scores = []
        for offset in offsets:
            beta = np.full(2, best)
            beta[axis] = max(0.0, best + offset)
            axis_scores.append(predictive_score(beta, isolated))
        directional.append(best + softmax(np.asarray(axis_scores) / 0.009) @ offsets)
    return tuple(directional), isolated
''' + s[end:]
s=s.replace('side, beta, 54, 10','side, beta, 54, 10, 0.055')
s=s.replace('beta = choose_spatial_strength(unary, weights, prior, side)','beta, isolated = choose_spatial_strength(unary, weights, prior, side)')
s=s.replace('frames, prior, side, beta)','frames, prior, side, beta, isolated)')
s=s.replace('side, beta, 68, 14','side, beta, 68, 14, isolated')
s=s.replace('frames, prior, side, beta, field_prior)','frames, prior, side, beta, isolated, field_prior)')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('spatial_reconstruction.py')
s=p.read_text()
s=s.replace('def depth_features(counts):','def depth_features(counts, h):')
s=s.replace('''    variance = np.mean(depth ** 2, axis=-1, keepdims=True)''','''    if h > 1:
        n, channels, sites = depth.shape
        local = neighbor_average(depth.reshape(n * channels, sites, 1), h).reshape(depth.shape)
        slope = (depth * local).sum(axis=(0, 2)) / (np.square(local).sum(axis=(0, 2)) + 1)
        attenuation = np.clip(slope, 0., 0.75) * 0.72
        depth -= attenuation[None, :, None] * local
        depth -= depth.mean(-1, keepdims=True)
    variance = np.mean(depth ** 2, axis=-1, keepdims=True)''')
s=s.replace('(residual - precision * self.field_gain).sum(axis=0)','residual.sum(axis=0)')
s=s.replace('def posterior(poses, weights, unary, frames, prior, side, beta, isolated, field_prior=None):','''def posterior(poses, weights, unary, frames, prior, side, beta, isolated, *,
              field_prior=None, native_states=False, edge_states=False):''')
s=s.replace('''    native = [np.zeros((n, (side - 2) ** 2, k), dtype=np.float32) for _ in range(4)]
    anchor = np.zeros((n, side, side, k), dtype=np.float32)
    boundaries = np.zeros((n, side, side, 2), dtype=np.float32)
    inverse = np.argsort(frames, axis=-1)[:, :(side - 2) ** 2]''','''    native = None
    if native_states:
        native = [np.zeros((n, (side - 2) ** 2, k), dtype=np.float32) for _ in range(4)]
        inverse = np.argsort(frames, axis=-1)[:, :(side - 2) ** 2]
    anchor = np.zeros((n, side, side, k), dtype=np.float32)
    boundaries = np.zeros((n, side, side, 2), dtype=np.float32) if edge_states else None''')
s=s.replace('spatial(log_unary.reshape(-1, sites, k), side, beta, 14, True,','spatial(log_unary.reshape(-1, sites, k), side, beta, 14, edge_states,')
s=s.replace('''        e = e.reshape(fields, hypotheses, side, side, 2)
        boundaries[sl] = (e * w[..., None]).sum(axis=1)
        native[0][sl] = (p[:, :, inverse[4]] * w).sum(axis=1)
        for round_index in range(3):
            idx = inverse[poses[sl, :, round_index]]
            gathered = np.take_along_axis(p, idx[..., None], axis=2)
            native[round_index + 1][sl] = (gathered * w).sum(axis=1)''','''        if edge_states:
            e = e.reshape(fields, hypotheses, side, side, 2)
            boundaries[sl] = (e * w[..., None]).sum(axis=1)
        if native_states:
            native[0][sl] = (p[:, :, inverse[4]] * w).sum(axis=1)
            for round_index in range(3):
                idx = inverse[poses[sl, :, round_index]]
                gathered = np.take_along_axis(p, idx[..., None], axis=2)
                native[round_index + 1][sl] = (gathered * w).sum(axis=1)''')
s=s.replace('depth = depth_features(counts)','depth = depth_features(counts, h)')
s=s.replace('''    _, _, native = posterior(poses, weights, unary, frames, prior, side, beta, isolated)''','''    _, _, native = posterior(poses, weights, unary, frames, prior, side, beta, isolated,
                             native_states=True)''')
s=s.replace('''    p, edges, _ = posterior(poses, weights, unary, frames, prior, side, beta, isolated, field_prior)''','''    p, edges, _ = posterior(poses, weights, unary, frames, prior, side, beta, isolated,
                            field_prior=field_prior, edge_states=True)''')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('spatial_reconstruction.py')
s=p.read_text().replace('side, beta, 54, 10, 0.055','side, beta, 72, 12, 0.055').replace('side, beta, 68, 14, isolated','side, beta, 96, 18, isolated')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('spatial_reconstruction.py')
s=p.read_text()
s=s.replace('''    _, _, structure = spatial(
        unary.reshape(-1, side * side, k) + np.log(prior), side, beta, 8,
        prior=prior, isolated=isolated
    )
    weights = softmax((scores + structure.reshape(scores.shape)) / 1.25, axis=-1)''','''    combined = scores.copy()
    for lo in range(0, len(poses), 24):
        sl = slice(lo, lo + 24)
        _, _, structure = spatial(
            unary[sl].reshape(-1, side * side, k) + np.log(prior), side, beta, 8,
            prior=prior, isolated=isolated
        )
        combined[sl] += structure.reshape(combined[sl].shape)
    weights = softmax(combined / 1.25, axis=-1)''')
s=s.replace('''        domain_prior = (field_prior if field_prior.ndim == 1 else
                        np.repeat(field_prior[sl], hypotheses, axis=0)[:, None, :])
        p, e, _ = spatial(log_unary.reshape(-1, sites, k), side, beta, 14, edge_states,
                          prior=domain_prior, isolated=isolated)
        fields = len(log_unary)
        p = p.reshape(fields, hypotheses, sites, k)
        w = weights[sl, :, None, None]''','''        active = weights[sl] > 0.001
        domain_prior = (field_prior if field_prior.ndim == 1 else
                        field_prior[sl][np.nonzero(active)[0], None, :])
        inferred, e, _ = spatial(log_unary[active], side, beta, 14, edge_states,
                                 prior=domain_prior, isolated=isolated)
        p = np.zeros_like(log_unary)
        p[active] = inferred
        w = unit(weights[sl] * active)[..., None, None]''')
s=s.replace('''            e = e.reshape(fields, hypotheses, side, side, 2)
            boundaries[sl] = (e * w[..., None]).sum(axis=1)''','''            padded_edges = np.zeros((len(p), hypotheses, side, side, 2), dtype=np.float32)
            padded_edges[active] = e
            boundaries[sl] = (padded_edges * w[..., None]).sum(axis=1)''')
p.write_text(s)
PY
sed -i 's/reshape(fields, side, side, k)/reshape(len(p), side, side, k)/' spatial_reconstruction.py
