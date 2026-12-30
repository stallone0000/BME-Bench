"""Local single-target expression model and atlas transfer."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

output_size = 1

class Net(nn.Module):
    def __init__(self,input_size,activef):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.fc2 = nn.Linear(64, 16)
        self.fc3 = nn.Linear(16, output_size)
        self.activef=activef
    def forward(self, x):
        if self.activef=='ReLU':
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
        if self.activef=='sigmoid':
            x = F.sigmoid(self.fc1(x))
            x = F.sigmoid(self.fc2(x))
        if self.activef=='tanh':
            x = F.tanh(self.fc1(x))
            x = F.tanh(self.fc2(x))
        x = self.fc3(x)
        return x

#EWC
def EWC(fisher,params,net):
    params_n = list(net.parameters())
    EWC=0
    i=0
    p=params_n[0]
    cost=(p-params[i])*fisher*(p-params[i])
    EWC=EWC+cost.sum()
    return EWC


def graph(AA):
    eps = 1e-12
    r, t = AA.shape
    adj_matrix = np.zeros((t+r, t+r))
    adj_matrix[:t,-r:]=AA.T
    adj_matrix[-r:,:t]=AA
    A = torch.tensor(adj_matrix, dtype=torch.float64)
    D = torch.diag(A.sum(1))
    degree = A.sum(dim=1)
    degree += eps
    D_sqrt_inv = 1 / degree.sqrt()
    D_sqrt_inv = torch.diag(D_sqrt_inv)
    L = D_sqrt_inv@(D - A)@D_sqrt_inv
    return L


def model(case, change):
    net = Net(len(change), 'ReLU').double()
    with torch.no_grad():
        for p, key in zip(net.parameters(), ('w','b','v','c','u','h')):
            p.copy_(torch.as_tensor(case[key]))
        net.fc1.weight.add_(torch.as_tensor(case['direction'] * change))
    return net.eval()


def penalty(case, change):
    net = model(case, change)
    ref = torch.as_tensor(case['w'])
    diff = net.fc1.weight - ref
    return (EWC(torch.as_tensor(case['precision']), [ref], net)
            + case['smooth'] * torch.trace(diff @ graph(case['motif']) @ diff.T))


# EDIT BELOW
from functools import lru_cache
from itertools import combinations, permutations, product

from scipy.special import logsumexp

from edges import _coalitions


_REGISTRATIONS = np.array(list(permutations(range(3))))


@lru_cache(maxsize=None)
def _transfers(d, k):
    supports = np.array(list(combinations(range(d), k)))
    signs = np.array(list(product((-1., 1.), repeat=k)))
    candidates = np.zeros((len(supports), len(signs), d))
    candidates[np.arange(len(supports))[:, None, None],
               np.arange(len(signs))[None, :, None],
               supports[:, None, :]] = signs
    return candidates.reshape(-1, d)


class _Response:
    """Evaluate candidate first-layer changes with a shared atlas pass."""

    def __init__(self, case, profiles):
        base = profiles @ case['w'].T + case['b']
        active = np.flatnonzero(np.any(case['direction'] != 0, axis=1))
        self.before = torch.from_numpy(base[:, active].copy())
        self.v = torch.from_numpy(case['v'][:, active].T.copy())
        self.u = torch.from_numpy(case['u'].T.copy())
        self.h = float(case['h'][0])
        self.second = torch.from_numpy(
            np.maximum(base, 0) @ case['v'].T + case['c'])
        self.direction = torch.from_numpy(
            (profiles[:, None, :] * case['direction'][active]).reshape(
                len(profiles) * len(active), profiles.shape[1]).T.copy())
        self.active_count = len(active)
        self.profile_count = len(profiles)
        self.before_relu = self.before.relu()

    def evaluate(self, candidates):
        if not self.active_count:
            base = (self.second.relu() @ self.u)[:, 0] + self.h
            return base.expand(len(candidates), -1)
        change = candidates @ self.direction
        change = change.reshape(len(candidates), self.profile_count, self.active_count)
        if candidates.requires_grad:
            change = (change + self.before).relu() - self.before_relu
        else:
            change.add_(self.before).relu_().sub_(self.before_relu)
        second = change @ self.v
        second.add_(self.second).relu_()
        return (second @ self.u)[..., 0] + self.h


def _log_registration_likelihood(case, predictions):
    n = len(case['y'])
    rows = np.arange(3)
    means = predictions.reshape(-1, n, 3, 3)[:, :, rows, _REGISTRATIONS]
    residual = case['y'][None, :, None, :] - means
    whitening = np.linalg.inv(np.linalg.cholesky(case['cov']))
    residual = residual @ whitening.transpose(0, 2, 1)
    distance = np.einsum('...i,...i->...', residual, residual)
    # The ordinary determinant is common to all candidates and states.
    # The damaged component has standard deviation four times larger.
    burst = float(case['burst'])
    with np.errstate(divide='ignore'):
        emissions = np.logaddexp(np.log1p(-burst) - 0.5 * distance,
                                 np.log(burst) - np.log(64.) - distance / 32)
        start = np.log(case['start'])
        transitions = np.log(case['move'])
    forward = emissions[:, 0] + start
    for g, transition in enumerate(transitions, start=1):
        forward = logsumexp(forward[:, :, None] + transition, axis=1) + emissions[:, g]
    return logsumexp(forward, axis=1)


@torch.inference_mode(False)
def infer(case):
    """Infer the transfer posterior and choose one adjustment for all readouts."""
    direction = case['direction']
    d = direction.shape[1]
    if not np.any(direction):
        return np.zeros(d)
    candidates = _transfers(d, int(case['k']))
    laplacian = graph(case['motif']).numpy()
    prior = (case['smooth'] * laplacian * (direction.T @ direction)
             + np.diag(np.sum(case['precision'] * direction**2, axis=0)))
    log_weights = -0.5 * np.einsum('bi,ij,bj->b', candidates, prior, candidates)

    tf, re = case['tf'], case['re']
    profiles = np.concatenate((np.repeat(tf[:, :, None, :], 3, axis=2),
                               np.repeat(re[:, None, :, :], 3, axis=1)), axis=-1)
    response = _Response(case, profiles.reshape(-1, d))
    for start in range(0, len(candidates), 512):
        batch = slice(start, start + 512)
        log_weights[batch] += _log_registration_likelihood(case, response.evaluate(torch.from_numpy(candidates[batch])).numpy())

    weights = np.exp(log_weights - np.max(log_weights))
    weights /= weights.sum()
    return _choose_adjustment(case, profiles.reshape(-1, d), candidates, weights)


class _Readouts:
    """Readouts for choosing one network from the transfer posterior."""

    def __init__(self, case, profiles):
        query = case['query']
        self.t = case['tf'].shape[-1]
        d = query.shape[1]
        mask, coefficients = _coalitions(d)
        self.coalition_count = len(mask)
        self.coefficients = torch.from_numpy(coefficients)
        panel = (query[:, None, :] * mask).reshape(-1, d)
        self.response = _Response(case, np.concatenate((panel, query, profiles)))
        # The query panel and the observed profile panel each contribute half
        # of the proxy for error on twenty clean profiles.
        self.expression_scale = torch.from_numpy(np.sqrt(np.repeat(
            [10 / len(query), 10 / len(profiles)], [len(query), len(profiles)])))
        self.w = torch.from_numpy(case['w'])
        self.direction = torch.from_numpy(case['direction'])

    def __call__(self, z):
        first = self.w + z[:, None, :] * self.direction
        norms = torch.linalg.vector_norm(first, dim=1)
        denominator = norms + norms.mean(dim=1, keepdim=True) * 1e-6
        normalized = first / denominator.clamp_min(torch.finfo(first.dtype).tiny)[:, None, :]
        left, right = normalized.split((self.t, z.shape[1] - self.t), dim=-1)
        binding = left.transpose(1, 2) @ right

        values = self.response.evaluate(z)
        panel = values[:, :4 * self.coalition_count].reshape(len(z), 4, -1)
        allocation = (panel - panel[..., :1]) @ self.coefficients
        strength = 2 * allocation.abs().mean(dim=1, keepdim=True)
        edges = torch.cat((allocation, strength), dim=1)
        expression = values[:, 4 * self.coalition_count:] * self.expression_scale
        return (binding.flatten(1), edges[:, :, :self.t].flatten(1),
                edges[:, :, self.t:].flatten(1), expression)


def _posterior_quadrature(weights):
    # Integrate the highest-mass hypotheses individually and use evenly
    # spaced quantiles of the remaining mass for the nonlinear readouts.
    order = np.argsort(-weights, kind='stable')
    head, tail = order[:8], order[8:]
    mass = weights[tail].sum()
    if mass < 1e-8:
        return head, weights[head] / weights[head].sum()
    quantiles = (np.arange(24) + 0.5) * (mass / 24)
    selected = tail[np.searchsorted(np.cumsum(weights[tail]), quantiles)]
    indices, groups = np.unique(np.r_[head, selected], return_inverse=True)
    masses = np.bincount(groups, weights=np.r_[weights[head], np.full(24, mass / 24)])
    return indices, masses


def _project_transfer(z, k):
    clipped = np.clip(z, -1, 1)
    if np.abs(clipped).sum() <= k:
        return clipped
    magnitude = np.abs(z)
    low, high = 0., magnitude.max()
    for _ in range(35):
        mid = (low + high) / 2
        if np.clip(magnitude - mid, 0, 1).sum() <= k:
            high = mid
        else:
            low = mid
    return np.sign(z) * np.clip(magnitude - high, 0, 1)


@torch.enable_grad()
def _choose_adjustment(case, profiles, candidates, weights):
    mean = weights @ candidates
    if weights.max() >= 1 - 1e-8:
        return mean
    k = int(case['k'])
    readouts = _Readouts(case, profiles)
    indices, masses = _posterior_quadrature(weights)
    hypotheses = candidates[indices]
    # A local correction removes the quadrature error in the first moment
    # of the transfers from the readouts' approximately linear component.
    correction = mean - masses @ hypotheses
    reference = np.stack((np.zeros_like(mean), mean, mean + correction))
    targets, scales = [], []
    with torch.no_grad():
        posterior = list(zip(*(readouts(batch) for batch in
                              torch.from_numpy(hypotheses).split(4))))
        for samples, (baseline, center, corrected), stabilizer in zip(
                posterior, readouts(torch.from_numpy(reference)), (.05, .06, .06, .5)):
            values = torch.cat(samples)
            baseline_error = (values - baseline).square().sum(dim=1)
            loss_weights = torch.from_numpy(masses) / (baseline_error + stabilizer)
            target = (loss_weights @ values) / loss_weights.sum()
            targets.append(target + corrected - center)
            scales.append(loss_weights.sum() / (0.25 + loss_weights @ baseline_error))

    mean_tensor = torch.from_numpy(mean)

    def objective(z):
        # The exact transfer risk also regularizes the quadrature-based terms.
        loss = 2 * (z - mean_tensor).square().sum() / k
        for value, target, scale in zip(readouts(z[None]), targets, scales):
            loss = loss + scale * (value[0] - target).square().sum()
        return loss

    estimate = mean
    step = 0.25
    for _ in range(5):
        current = torch.tensor(estimate, requires_grad=True)
        loss = objective(current)
        gradient, = torch.autograd.grad(loss, current)
        gradient = gradient.numpy()
        if np.max(np.abs(gradient)) < 1e-7:
            break
        step = min(step * 1.5, 0.25 / np.max(np.abs(gradient)))
        for _ in range(5):
            proposal = _project_transfer(estimate - step * gradient, k)
            with torch.no_grad():
                candidate_loss = objective(torch.from_numpy(proposal)).item()
            if candidate_loss < loss.item():
                estimate = proposal
                break
            step *= 0.5
        else:
            break
    return estimate
