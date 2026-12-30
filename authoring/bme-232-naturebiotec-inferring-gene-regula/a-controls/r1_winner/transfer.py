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


_PERMUTATIONS = np.array(list(permutations(range(3))))
_PAIR_BUDGET = 12000


@lru_cache(maxsize=32)
def _candidates(d, k):
    supports = np.array(list(combinations(range(d), k)))
    signs = np.array(list(product((-1, 1), repeat=k)))
    values = np.zeros((len(supports), len(signs), d))
    values[np.arange(len(supports))[:, None, None],
           np.arange(len(signs))[None, :, None], supports[:, None, :]] = signs
    return values.reshape(-1, d)


def _log_prior(case, values):
    delta = case['direction']
    q = np.diag(np.sum(case['precision'] * delta**2, axis=0))
    q += case['smooth'] * graph(case['motif']).numpy() * (delta.T @ delta)
    log_prior = -0.5 * np.sum((values @ q) * values, axis=1)
    return log_prior - logsumexp(log_prior)


class _Release:
    def __init__(self, case, state, count):
        self.groups = []
        self.starts_stream = case['epoch'] == 0
        self.start = case['start'].copy() if self.starts_stream else None
        high, outlet = state.get('carry', (0., 0.))
        burst = float(case['burst'])
        self.log_ordinary = np.log1p(-burst) if burst < 1 else -np.inf
        # Whitening removes the shared covariance determinant. A damaged
        # triplet has four times the standard deviation in three dimensions.
        self.log_damage = np.log(burst) - 3 * np.log(4) if burst > 0 else -np.inf
        self.inv_cholesky = np.linalg.inv(np.linalg.cholesky(case['cov']))
        tf, re = case['tf'], case['re']
        residual = (re[:, _PERMUTATIONS] - (tf @ case['load'])[:, None]) / case['scatter']
        profile_log = -0.5 * np.sum(np.where(re[:, _PERMUTATIONS] != 0, residual**2, 0),
                                    axis=(2, 3))
        transition = [case['bridge'], *case['move']]
        forward = np.empty_like(profile_log)
        backward = np.zeros_like(profile_log)
        for g, scores in enumerate(profile_log):
            with np.errstate(divide='ignore'):
                if g:
                    incoming = logsumexp(forward[g-1, :, None] + np.log(transition[g]), axis=0)
                elif self.starts_stream:
                    incoming = np.log(self.start)
                else:
                    rows = state['registration'][state['reachable']]
                    incoming = np.log(transition[0][rows].sum(axis=0))
            forward[g] = incoming + scores
            forward[g] -= np.max(forward[g])
        for g in range(len(tf)-1, 0, -1):
            with np.errstate(divide='ignore'):
                backward[g-1] = logsumexp(
                    np.log(transition[g]) + profile_log[g] + backward[g], axis=1)
            backward[g-1] -= np.max(backward[g-1])
        profile_mass = forward + backward
        # Screen implausible registration paths using only the paired-profile
        # law. Keep their relative emission weights in the response filter.
        chosen = profile_mass >= np.max(profile_mass, axis=1, keepdims=True) - 30
        previous = state.get('registration', np.arange(6))
        reachable = state.get('reachable', np.ones(6, dtype=bool))
        panels = []
        offset = 0
        for g, (a, b) in enumerate(case['retain']):
            high = a * high + (1-a) * case['source']
            outlet = b * outlet + (1-b) * high
            current = np.flatnonzero(chosen[g])
            matrix = transition[g][np.ix_(previous, current)].copy()
            continuity = matrix * (previous[:, None] == current) * (2*case['keep'][g] - 1)
            y = self.inv_cholesky[g] @ case['y'][g]
            shift = self.inv_cholesky[g] @ case['shift'][g]
            scores = profile_log[g, current]
            scores = scores - np.max(scores)
            size = len(current) * 3
            initial = self.start[current] if g == 0 and self.starts_stream else None
            self.groups.append((outlet, slice(offset, offset+size), matrix, continuity,
                                y, shift, scores, initial))
            offset += size
            x = np.concatenate((np.broadcast_to(tf[g], (len(current), *tf[g].shape)),
                                re[g, _PERMUTATIONS[current]]), axis=-1)
            panels.append(x.reshape(-1, x.shape[-1]))
            reachable = initial > 0 if initial is not None else reachable @ (matrix > 0)
            previous = current
        self.profiles = np.concatenate(panels)
        self.unique_profiles, self.profile_index = np.unique(self.profiles, axis=0,
                                                            return_inverse=True)
        self.profile_index = self.profile_index.ravel()
        self.forecast = np.empty((count, offset), dtype=np.float64)
        self.computed = np.zeros(count, dtype=bool)
        state['carry'] = high, outlet
        state['registration'] = previous
        state['reachable'] = reachable

    def predict(self, atlas, values, indices):
        missing = indices[~self.computed[indices]]
        if not len(missing):
            return
        first, second = atlas.prepare(self.unique_profiles)
        # Bound intermediate storage when the complete transfer catalogue is needed.
        for batch in np.array_split(missing, (len(missing) + 383) // 384):
            response = atlas.responses(self.unique_profiles, first, second, values[batch])
            response = response[:, self.profile_index]
            for g, (_, columns, *_) in enumerate(self.groups):
                response[:, columns] = (response[:, columns].reshape(len(batch), -1, 3)
                                        @ self.inv_cholesky[g].T).reshape(len(batch), -1)
            self.forecast[batch] = response
        self.computed[missing] = True

    def advance(self, left, right, log_weight, alpha):
        for mix, columns, trans, continuity, y, shift, scores, initial in self.groups:
            prediction = self.forecast[left, columns]
            if right is not None:
                prediction = (1-mix)*prediction + mix*self.forecast[right, columns]
            residual = y - prediction.reshape(len(left), -1, 3)
            if initial is None:
                total = (alpha[:, :, 0] + alpha[:, :, 1]) @ trans
                contrast = (alpha[:, :, 0] - alpha[:, :, 1]) @ continuity
                predicted = np.stack((total + contrast, total - contrast), axis=-1) * 0.5
            else:
                predicted = np.broadcast_to(initial[None, :, None] * 0.5,
                                            (*residual.shape[:2], 2))
            squared = np.stack((np.sum((residual-shift)**2, axis=2),
                                np.sum((residual+shift)**2, axis=2)), axis=2)
            emission = np.logaddexp(self.log_ordinary - 0.5*squared,
                                    self.log_damage - squared/32) + scores[None, :, None]
            peak = np.max(np.where(predicted > 0, emission, -np.inf), axis=(1, 2))
            live = np.isfinite(peak)
            centered = emission - np.where(live, peak, 0)[:, None, None]
            np.exp(np.where(predicted > 0, centered, -np.inf), out=centered)
            alpha = predicted * centered
            mass = alpha.sum(axis=(1, 2))
            normalizer = np.where(live, mass, 1.)
            log_weight = log_weight + peak + np.log(normalizer)
            alpha /= normalizer[:, None, None]
        return log_weight, alpha

    def misfit(self, left, right):
        # A concentrated beam can still be wrong when an earlier search
        # missed one of the contexts. Large innovations trigger a new search.
        excess = 0.
        for mix, columns, _, _, y, shift, _, _ in self.groups:
            predicted = ((1-mix)*self.forecast[left, columns]
                         + mix*self.forecast[right, columns]).reshape(-1, 3)
            residual = y - predicted
            distance = min(np.min(np.sum((residual-shift)**2, axis=1)),
                           np.min(np.sum((residual+shift)**2, axis=1)))
            excess += min(distance, 20.)
        return excess > 8 * len(self.groups)


class _Atlas:
    def __init__(self, case):
        self.active = np.any(case['direction'] != 0, axis=1)
        self.w = case['w']
        self.b = case['b']
        self.delta = case['direction'][self.active]
        self.v = case['v'][:, self.active]
        self.fixed_v = case['v'][:, ~self.active]
        self.c, self.u, self.h = case['c'], case['u'].ravel(), float(case['h'][0])

    def prepare(self, x):
        first = x @ self.w.T + self.b
        second = np.maximum(first[:, ~self.active], 0) @ self.fixed_v.T + self.c
        return first[:, self.active], second

    def responses(self, x, first, second, changes):
        # Contract the large batch over only the first-layer rows that can move.
        if self.delta.size == 0:
            response = np.maximum(second, 0) @ self.u + self.h
            return np.broadcast_to(response, (len(changes), len(x))).copy()
        features = (x[:, None, :] * self.delta).reshape(-1, x.shape[1])
        preactivation = (changes @ features.T).reshape(len(changes), *first.shape) + first
        hidden = np.maximum(preactivation, 0).reshape(-1, len(self.delta))
        second_layer = (hidden @ self.v.T).reshape(len(changes), len(x), -1) + second
        return np.maximum(second_layer, 0) @ self.u + self.h


def _top(weights, count):
    return np.argsort(-weights, kind='stable')[:count]


def _marginal(indices, log_weight, count):
    return np.bincount(indices, weights=np.exp(log_weight - logsumexp(log_weight)),
                       minlength=count)


def _cross(left, right, count):
    return (left[:, None] * count + right).ravel()


def _evaluate(history, atlas, values, prior, filtered, codes):
    count = len(values)
    left, right = np.divmod(codes, count)
    indices = np.unique(np.concatenate((left, right)))
    first_weight, first_alpha = filtered
    weight, alpha = first_weight[left] + prior[right], first_alpha[left]
    for packet in history:
        packet.predict(atlas, values, indices)
        weight, alpha = packet.advance(left, right, weight, alpha)
    return weight, alpha


@lru_cache(maxsize=8)
def _edge_design(d):
    # Rotations balance the position of every column in the sampled orders.
    order = np.random.default_rng(481).permutation(d)
    orders = [np.roll(base, j) for base in (order, order[::-1]) for j in range(d)]
    orders = np.asarray(orders)
    codes = np.c_[np.zeros(len(orders), dtype=int), np.cumsum(1 << orders, axis=1)]
    masks, inverse = np.unique(codes, return_inverse=True)
    inverse = inverse.reshape(codes.shape)
    design = np.zeros((len(masks), d))
    np.add.at(design, (inverse[:, 1:], orders), 1 / len(orders))
    np.add.at(design, (inverse[:, :-1], orders), -1 / len(orders))
    return (masks[:, None] & (1 << np.arange(d))) != 0, design


def _binding(atlas, change, t, derivative=False):
    w = atlas.w.T.copy()
    w[:, atlas.active] += change[:, None] * atlas.delta.T
    norm = np.linalg.norm(w, axis=1)
    denom = norm + 1e-6 * norm.mean()
    safe = np.where(denom > 0, denom, 1.)
    normalized = w / safe[:, None]
    binding = normalized[:t] @ normalized[t:].T
    if not derivative:
        return binding.ravel()
    dot = np.sum(w[:, atlas.active] * atlas.delta.T, axis=1)
    slope = np.divide(dot, norm, out=np.zeros_like(dot), where=norm > 0)
    own = np.zeros_like(w)
    own[:, atlas.active] = atlas.delta.T
    own = (own - normalized * slope[:, None]) / safe[:, None]
    d = len(change)
    grad = binding[:, :, None] * (-1e-6 / d) * (
        1/safe[:t, None, None] + 1/safe[None, t:, None]) * slope
    left, right = np.indices(binding.shape)
    grad[left, right, left] += (own[:t] @ normalized[t:].T)
    grad[left, right, right+t] += (normalized[:t] @ own[t:].T)
    return binding.ravel(), grad.reshape(-1, d)


def _allocation(response, design, t):
    raw = response.reshape(4, len(design)) @ design
    panel = np.vstack((raw, 2*np.abs(raw).mean(axis=0)))
    return raw, panel[:, :t].ravel(), panel[:, t:].ravel()


def _project(change, k):
    amplitude = np.abs(change)
    if np.minimum(amplitude, 1).sum() <= k:
        return np.clip(change, -1, 1)
    low, high = 0., amplitude.max()
    for _ in range(32):
        middle = (low + high) * 0.5
        if np.clip(amplitude - middle, 0, 1).sum() > k:
            low = middle
        else:
            high = middle
    return np.sign(change) * np.clip(amplitude - high, 0, 1)


def _commit(case, atlas, packet, values, probabilities):
    mean = probabilities @ values
    if probabilities.max() > .997 or not atlas.delta.size:
        return mean

    # Preserve isolated posterior modes and integrate the remaining mass by
    # stratified quadrature over the transfer catalogue.
    order = _top(probabilities, len(values))
    keep = order[:16]
    tail = probabilities.copy()
    tail[keep] = 0
    tail_mass = tail.sum()
    masses = probabilities[keep]
    if tail_mass > 1e-5:
        cdf = np.cumsum(tail)
        draws = np.searchsorted(cdf, tail_mass * (np.arange(24) + .5) / 24)
        extra, multiplicity = np.unique(draws, return_counts=True)
        keep = np.r_[keep, extra]
        masses = np.r_[masses, tail_mass * multiplicity / 24]

    d = len(mean)
    t = d // 2
    k = int(case['k'])
    masks, design = _edge_design(d)
    masked = (case['query'][:, None] * masks).reshape(-1, d)
    typical = np.concatenate([
        packet.profiles[columns].reshape(-1, 3, d)[np.argmax(scores)]
        for _, columns, _, _, _, _, scores, _ in packet.groups
    ])
    probes = np.vstack((case['query'], typical))
    profiles = np.vstack((masked, probes))
    first, second = atlas.prepare(profiles)
    split = len(masked)
    hypotheses = np.vstack((np.zeros(d), values[keep]))
    responses = atlas.responses(profiles, first, second, hypotheses)
    sample = [np.array([_binding(atlas, z, t) for z in hypotheses])]
    allocations = [_allocation(row[:split], design, t)[1:] for row in responses]
    sample.extend(np.array(axis) for axis in zip(*allocations))
    sample.append(responses[:, split:])
    expression_scale = 20 / len(probes)
    targets = [mean]
    scales = [np.sqrt(1 / (k+1))]
    for observed, stabilizer, expansion in zip(sample, (.05, .16, .16, .5),
                                               (1, 1, 1, expression_scale)):
        baseline = np.sum((observed[1:] - observed[0])**2, axis=1) * expansion
        weight = masses / (baseline + stabilizer)
        targets.append((weight @ observed[1:]) / weight.sum())
        scales.append(np.sqrt(weight.sum() * expansion))

    def residual(change, jacobian):
        binding, binding_grad = _binding(atlas, change, t, derivative=True)
        active = first + (profiles * change) @ atlas.delta.T
        second_active = np.maximum(active, 0) @ atlas.v.T + second
        prediction = np.maximum(second_active, 0) @ atlas.u + atlas.h
        raw, tf, re = _allocation(prediction[:split], design, t)
        readouts = (change, binding, tf, re, prediction[split:])
        error = np.concatenate([(x-y)*s for x, y, s in zip(readouts, targets, scales)])
        if not jacobian:
            return error
        gradient = (((second_active > 0) * atlas.u) @ atlas.v * (active > 0)
                    ) @ atlas.delta * profiles
        raw_grad = (design.T @ gradient[:split].reshape(4, len(design), d))
        abs_grad = 2 * (np.sign(raw)[:, :, None] * raw_grad).mean(axis=0)
        edge_grad = np.concatenate((raw_grad, abs_grad[None]))
        gradients = (np.eye(d), binding_grad, edge_grad[:, :t].reshape(-1, d),
                     edge_grad[:, t:].reshape(-1, d), gradient[split:])
        return error, np.concatenate([g*s for g, s in zip(gradients, scales)])

    estimate = mean
    for _ in range(3):
        error, jacobian = residual(estimate, True)
        step = np.linalg.solve(jacobian.T @ jacobian + np.eye(d) * .025,
                               -jacobian.T @ error)
        if np.max(np.abs(step)) < 1e-5:
            break
        baseline = error @ error
        for fraction in (1., .5, .25):
            proposal = _project(estimate + fraction * step, k)
            error = residual(proposal, False)
            if error @ error < baseline:
                estimate = proposal
                break
        else:
            break
    return estimate


def infer(case):
    """Filter registration, instrument polarity and the two context transfers."""
    state = case['state']
    d = case['w'].shape[1]
    values = _candidates(d, int(case['k']))
    count = len(values)
    atlas = _Atlas(case)
    packet = _Release(case, state, count)
    if case['epoch'] == 0:
        prior = state['prior'] = _log_prior(case, values)
        indices = np.arange(count)
        packet.predict(atlas, values, indices)
        weight, alpha = packet.advance(indices, None, prior, None)
        state['filtered'] = weight, alpha
        probabilities = _marginal(indices, weight, count)
    else:
        prior = state['prior']
        history = state.setdefault('history', [])
        history.append(packet)
        if case['epoch'] == 1:
            first_weight, first_alpha = state['filtered']
            first_count = min(count, max(1, _PAIR_BUDGET // count))
            diffuse = first_weight.max() - logsumexp(first_weight) < np.log(.997)
            if not diffuse and count**2 > _PAIR_BUDGET:
                first_count = 1
            first = _top(first_weight, first_count)
            left, right = np.repeat(first, count), np.tile(np.arange(count), len(first))
            codes = left*count + right
            packet.predict(atlas, values, np.arange(count))
            weight, alpha = packet.advance(left, right, first_weight[left] + prior[right],
                                           first_alpha[left])
            if first_count < count and diffuse:
                # Explore additional context-0 hypotheses using the context-1
                # marginal from the initial set of conditional evaluations.
                right_mass = _marginal(right, weight, count)
                width = min(64, count)
                first_more = _top(first_weight, min(64, count))[first_count:]
                extra = _cross(first_more, _top(right_mass, width), count)
                if len(extra):
                    extra_left, extra_right = np.divmod(extra, count)
                    extra_weight, extra_alpha = packet.advance(
                        extra_left, extra_right, first_weight[extra_left] + prior[extra_right],
                        first_alpha[extra_left])
                    codes = np.concatenate((codes, extra))
                    weight = np.concatenate((weight, extra_weight))
                    alpha = np.concatenate((alpha, extra_alpha))
                    left, right = np.divmod(codes, count)
        else:
            codes, weight, alpha = state['pairs']
            left, right = np.divmod(codes, count)
            packet.predict(atlas, values, np.unique(np.concatenate((left, right))))
            weight, alpha = packet.advance(left, right, weight, alpha)
            if len(codes) < count**2:
                left_mass = _marginal(left, weight, count)
                right_mass = _marginal(right, weight, count)
                order_left = np.argmax(left_mass)
                order_right = np.argmax(right_mass)
                incumbent = np.argmax(weight)
                # Revisit individual transfers against the best supported partners.
                # This restores candidates missed while the second context was weak.
                uncertain = min(left_mass.max(), right_mass.max()) < .995
                if uncertain or packet.misfit(left[incumbent], right[incumbent]):
                    left_anchors = np.unique(np.r_[left[incumbent], order_left])
                    right_anchors = np.unique(np.r_[right[incumbent], order_right])
                    all_indices = np.arange(count)
                    proposals = np.r_[_cross(left_anchors, all_indices, count),
                                      _cross(all_indices, right_anchors, count),
                                      _cross(_top(left_mass, 20), _top(right_mass, 20), count)]
                    new = np.setdiff1d(proposals, codes)
                    if len(new):
                        new_weight, new_alpha = _evaluate(
                            history, atlas, values, prior, state['filtered'], new)
                        codes = np.concatenate((codes, new))
                        weight = np.concatenate((weight, new_weight))
                        alpha = np.concatenate((alpha, new_alpha))
                        left, right = np.divmod(codes, count)
        probabilities = _marginal(right if case['source'] else left, weight, count)
        if count**2 <= _PAIR_BUDGET:
            state['pairs'] = codes, weight, alpha
        else:
            width = max(256, min(3000, np.count_nonzero(weight >= weight.max() - 22)))
            keep = _top(weight, width)
            state['pairs'] = codes[keep], weight[keep], alpha[keep]
    estimate = _commit(case, atlas, packet, values, probabilities)
    if case['epoch'] == 5:
        state.clear()
    return estimate
