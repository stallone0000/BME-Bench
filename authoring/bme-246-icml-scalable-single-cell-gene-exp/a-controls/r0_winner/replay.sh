set -eu
cat > reconstruction.py <<'PY'
"""Inference for the calibrated partial-panel count model."""

import numpy as np
from scipy.special import gammaln, logsumexp
from threadpoolctl import threadpool_limits
import torch


def spike_prior(spike, exposure):
    """Estimate the field's log-efficiency spread from the spike panel."""
    scales = np.geomspace(0.075, 1.4, 24)
    nodes = np.linspace(-6, 6, 121)
    log_eff = scales[:, None] * nodes
    log_rate = np.log(exposure) + log_eff
    log_mass = -0.5 * nodes**2
    log_mass -= logsumexp(log_mass)
    evidence = logsumexp(
        spike[:, None, None] * log_rate - np.exp(log_rate)
        - gammaln(spike[:, None, None] + 1) + log_mass,
        axis=-1,
    ).sum(axis=0)
    mass = np.exp(evidence - evidence.max() - 0.5 * (np.log(scales / 0.32) / 0.95)**2)
    return np.exp(mass @ np.log(scales) / mass.sum())


class CountModel:
    def __init__(self, counts, depth, profiles, theta, ambient, spike, exposure, grid):
        self.counts = counts.astype(np.float32)
        self.theta = theta
        self.spike = spike
        self.exposure = exposure
        self.log_sd = spike_prior(spike, exposure)
        self.log_eff = np.zeros_like(theta)
        self.mixture = (
            profiles[:, None, :] * (1 - grid[None, :, None]) + ambient * grid[None, :, None]
        ).reshape(-1, len(theta))
        self.grid_size = grid.size
        self.depth = depth
        self.counts_plus_theta = self.counts + theta.astype(np.float32)
        # A shared depth gives one exact matrix product for all cells at that depth.
        # For continuously varying depths, expand the log-normalizer around a nearby
        # depth using its first three derivatives in log-depth.
        log_depth = np.log(depth)
        unique, groups = np.unique(log_depth, return_inverse=True)
        if unique.size > 24:
            groups = np.floor((log_depth - log_depth.min()) / 0.25).astype(int)
        order = np.argsort(groups, kind="stable")
        blocks = np.split(order, np.flatnonzero(np.diff(groups[order])) + 1)
        self.blocks = []
        for rows in blocks:
            anchor = log_depth[rows].mean()
            offsets = log_depth[rows] - anchor
            if np.max(np.abs(offsets)) < 1e-10:
                offsets = None
            self.blocks.append((rows, np.exp(anchor), offsets))

    def fit_efficiency(self, joint=None):
        blocks = []
        if joint is not None:
            for rows, depth, offsets in self.blocks:
                posterior = joint[rows]
                blocks.append((depth, posterior.sum(axis=0)[:, None], posterior.T @ self.counts[rows]))
        variance = self.log_sd**2
        for _ in range(6):
            efficiency = np.exp(self.log_eff)
            rate = self.exposure * efficiency
            score = self.spike - rate - self.log_eff / variance
            curvature = rate + 1 / variance
            for depth, mass, counts in blocks:
                mu = depth * self.mixture * efficiency
                share = self.theta / (self.theta + mu)
                score += np.sum(share * (counts - mass * mu), axis=0)
                curvature += np.sum(share * (1 - share) * (counts + mass * self.theta), axis=0)
            self.log_eff += np.clip(score / curvature, -0.6, 0.6)

    def likelihood(self):
        ratios = self.mixture * np.exp(self.log_eff) / self.theta
        log_mix = np.log(self.mixture)
        log_mix -= log_mix.mean(axis=0)
        result = self.counts @ log_mix.T.astype(np.float32)
        for rows, depth, offsets in self.blocks:
            scaled = depth * ratios
            log_norm = np.log1p(scaled)
            log_norm -= log_norm.mean(axis=0)
            counts = self.counts_plus_theta[rows]
            correction = counts @ log_norm.T.astype(np.float32)
            if offsets is not None:
                p = scaled / (1 + scaled)
                q = p * (1 - p)
                for degree, derivative in enumerate((p, q / 2, q * (1 - 2 * p) / 6), 1):
                    centered = derivative - derivative.mean(axis=0)
                    correction += (counts @ centered.T.astype(np.float32)) * (
                        offsets[:, None] ** degree
                    ).astype(np.float32)
            result[rows] -= correction
        result -= result.max(axis=1, keepdims=True)
        np.exp(result, out=result)
        return result.reshape(-1, 5, 3, self.grid_size)


def normalize(values):
    return values / values.sum(axis=-1, keepdims=True)


def chain(emission, paths, transition, initial, learn):
    """Pass extrinsic messages along open tracks and collect expected transitions."""
    local = np.ascontiguousarray(emission[paths.T])
    left = np.empty_like(local)
    right = np.empty_like(local)
    left[0] = initial
    right[-1] = 1
    for idx in range(1, local.shape[0]):
        left[idx] = normalize((left[idx - 1] * local[idx - 1]) @ transition)
    for idx in range(local.shape[0] - 2, -1, -1):
        right[idx] = normalize((right[idx + 1] * local[idx + 1]) @ transition.T)
    message = normalize(left * right)
    ordered = np.empty_like(emission)
    ordered[paths.T] = message
    if not learn:
        return ordered, None, None

    states = local.shape[-1]
    source = (left[:-1] * local[:-1]).reshape(-1, states)
    target = (right[1:] * local[1:]).reshape(-1, states)
    edge_mass = ((source @ transition) * target).sum(axis=1, keepdims=True)
    pairs = transition * ((source / edge_mass).T @ target)
    starts = normalize(left[0] * right[0] * local[0]).sum(axis=0)
    return ordered, pairs, starts


class StateTrack:
    def __init__(self, paths, size, persistence):
        self.paths = paths
        self.initial = np.full(size, 1 / size, dtype=np.float32)
        self.initial_prior = 8 * self.initial
        self.transition = persistence * np.eye(size, dtype=np.float32) + (1 - persistence) * self.initial
        self.transition_prior = 12 * self.transition

    def update(self, emission, learn):
        message, pairs, starts = chain(emission, self.paths, self.transition, self.initial, learn)
        if learn:
            self.transition = normalize(pairs + self.transition_prior)
            self.initial = normalize(starts + self.initial_prior)
        return message


class AmbientTrack:
    def __init__(self, paths, grid):
        self.paths = paths
        delta = grid[:, None] - grid
        self.smoothing = normalize(np.exp(-0.5 * (delta / 0.050)**2)).astype(np.float32)
        self.persistence = np.stack([
            np.eye(grid.size, dtype=np.float32),
            normalize(np.exp(-0.5 * (delta / 0.057)**2)).astype(np.float32),
        ])
        self.jitter = np.stack([
            normalize(np.exp(-0.5 * (delta / sd)**2)).astype(np.float32)
            for sd in (0.026, 0.065, 0.125)
        ])
        self.steps = np.array([0.70, 0.23, 0.07], dtype=np.float32)
        self.noise = np.array([0.34, 0.52, 0.14], dtype=np.float32)
        self.initial = np.full(grid.size, 1 / grid.size, dtype=np.float32)
        self.reset = self.initial.copy()

    def update(self, emission, learn):
        kernel_parts = self.noise[:, None, None] * self.jitter
        kernel = kernel_parts.sum(axis=0)
        transition_parts = self.steps[:, None, None] * np.concatenate((
            self.persistence, np.broadcast_to(self.reset, self.persistence[:1].shape)
        ))
        transition = transition_parts.sum(axis=0)
        hidden_emission = emission @ kernel.T
        message, pairs, starts = chain(hidden_emission, self.paths, transition, self.initial, learn)
        if learn:
            jumps = transition_parts * (pairs / transition)
            mixture = jumps.sum(axis=(1, 2))
            self.steps = normalize(mixture + [18, 7, 2]).astype(np.float32)
            self.reset = normalize(jumps[-1].sum(axis=0) @ self.smoothing + 3 / self.reset.size)
            self.initial = normalize(starts @ self.smoothing + 3 / self.reset.size)
            joint = kernel * ((message / (message * hidden_emission).sum(axis=1, keepdims=True)).T @ emission)
            component_mass = (kernel_parts * (joint / kernel)).sum(axis=(1, 2))
            self.noise = normalize(component_mass + [10, 15, 4]).astype(np.float32)
        return normalize(message @ kernel)


def posterior(likelihood, messages):
    lineage, response, ambient = messages
    joint = likelihood * lineage[:, :, None, None]
    joint *= response[:, None, :, None]
    joint *= ambient[:, None, None, :]
    flattened = joint.reshape(len(joint), -1)
    flattened /= flattened.sum(axis=1, keepdims=True)
    return joint


def infer(decoder, head, latent, genes, assay):
    with threadpool_limits(limits=1), torch.no_grad():
        # Canonicalize before decoder softmax, masking and all numeric reductions.
        order = genes.argsort()
        queries = genes[order].expand(len(latent), -1)
        profiles, theta = head.forward(decoder.forward(latent, queries), queries, 1.0)
        measured = assay["counts"][0, order] >= 0
        columns = order[measured]
        grid = (np.arange(21, dtype=np.float64) + 0.5) / 21
        model = CountModel(
            assay["counts"][:, columns].numpy(), assay["depth"].numpy(),
            profiles[:, measured].numpy(), theta[0, measured].numpy(),
            assay["ambient"][columns].numpy(), assay["spike"][columns].numpy(),
            assay["exposure"], grid,
        )
        # All spikes inform the amount of field-wide efficiency variation.
        model.log_sd = spike_prior(assay["spike"].numpy(), assay["exposure"])
        paths = assay["paths"].numpy()
        tracks = (StateTrack(paths[0], 5, 0.87), StateTrack(paths[1], 3, 0.82), AmbientTrack(paths[2], grid))
        messages = [np.full((len(model.counts), size), 1 / size, dtype=np.float32)
                    for size in (5, 3, grid.size)]
        model.fit_efficiency()
        likelihood = model.likelihood()
        for sweep in range(10):
            for axis, track in enumerate(tracks):
                evidence = likelihood
                for other, message in enumerate(messages):
                    if other != axis:
                        shape = [len(evidence), 1, 1, 1]
                        shape[other + 1] = message.shape[1]
                        evidence = evidence * message.reshape(shape)
                reduce = tuple(dim for dim in (1, 2, 3) if dim != axis + 1)
                emission = evidence.sum(axis=reduce)
                emission = normalize(emission + np.finfo(np.float32).tiny)
                updated = track.update(emission, 1 <= sweep < 8)
                messages[axis] = 0.80 * updated + 0.20 * messages[axis]
            if sweep in (2, 5, 7):
                joint = posterior(likelihood, messages).reshape(len(likelihood), -1)
                model.fit_efficiency(joint)
                likelihood = model.likelihood()

        joint = posterior(likelihood, messages).astype(np.float64)
        weights = normalize(joint.sum(axis=3).reshape(-1, 15))
        fraction = normalize(joint.sum(axis=(1, 2))) @ grid
        return torch.from_numpy(weights), torch.from_numpy(fraction)
PY
python3 - <<'PY'
from pathlib import Path
path = Path('nnets.py')
text = path.read_text()
path.write_text(text.replace('        raise NotImplementedError("implement the inverse measurement model")', '        from reconstruction import infer\n\n        return infer(self, head, latent, genes, assay)'))
PY
python3 smoke.py
python3 - <<'PY'
from pathlib import Path
p=Path('reconstruction.py')
s=p.read_text().replace('def __init__(self, counts, depth, profiles, theta, ambient, spike, exposure, grid):','def __init__(self, counts, depth, profiles, theta, ambient, spike, exposure, log_sd, grid):').replace('self.log_sd = spike_prior(spike, exposure)','self.log_sd = log_sd').replace('        self.depth = depth\n','').replace('self.steps = np.array([0.70, 0.23, 0.07]','self.steps = np.array([0.82, 0.11, 0.07]').replace('            assay["exposure"], grid,','            assay["exposure"], spike_prior(assay["spike"].numpy(), assay["exposure"]), grid,').replace('        # All spikes inform the amount of field-wide efficiency variation.\n        model.log_sd = spike_prior(assay["spike"].numpy(), assay["exposure"])\n','').replace('        for sweep in range(10):','        for sweep in range(14):').replace('track.update(emission, 1 <= sweep < 8)','track.update(emission, 1 <= sweep < 12)').replace('if sweep in (2, 5, 7):','if sweep in (2, 5, 8, 11):')
p.write_text(s)
PY
python3 smoke.py
ls -la
python3 - <<'PY'
from pathlib import Path
p=Path('reconstruction.py')
s=p.read_text().replace('head.forward(decoder.forward(latent, queries), queries, 1.0)', 'head(decoder(latent, queries), queries, 1.0)')
s=s.replace('        self.blocks = []\n        for rows in blocks:\n            anchor = log_depth[rows].mean()\n            offsets = log_depth[rows] - anchor', '        self.blocks = []\n        for rows in blocks:\n            block_depth = log_depth[rows]\n            anchor = block_depth.mean()\n            offsets = block_depth - anchor')
s=s.replace('blocks.append((depth, posterior.sum(axis=0)[:, None], posterior.T @ self.counts[rows]))', '''mass = posterior.sum(axis=0)[:, None]
                counts = posterior.T @ self.counts[rows]
                blocks.append((depth, mass, counts))''')
p.write_text(s)
PY
python3 smoke.py
python3 smoke.py --panel
