cat > receiver.py <<'PY'
"""Inference for the calibrated packet, contact, and source models."""
import numpy as np
from numba import njit
from scipy.linalg import cholesky_banded, cho_solve_banded, solve_banded
from scipy.special import ndtri
from threadpoolctl import threadpool_limits


@njit
def contact_pass(emission, refresh, prior):
    """Forward and backward messages on the observation clock."""
    n, channels, states = emission.shape
    forward = np.empty_like(emission)
    backward = np.empty_like(emission)
    prob = np.empty_like(emission)
    for c in range(channels):
        for t in range(n):
            scale = 0.
            for s in range(states):
                p = prior[s] if t == 0 else (1 - refresh) * forward[t-1, c, s] + refresh * prior[s]
                p *= emission[t, c, s]
                forward[t, c, s] = p
                scale += p
            for s in range(states):
                forward[t, c, s] /= scale
        for s in range(states):
            backward[n-1, c, s] = 1.
        for t in range(n-1, -1, -1):
            total = 0.
            for s in range(states):
                p = forward[t, c, s] * backward[t, c, s]
                prob[t, c, s] = p
                total += p
            for s in range(states):
                prob[t, c, s] /= total
            if t > 0:
                shared = 0.
                for s in range(states):
                    shared += prior[s] * emission[t, c, s] * backward[t, c, s]
                scale = 0.
                for s in range(states):
                    p = (1 - refresh) * emission[t, c, s] * backward[t, c, s] + refresh * shared
                    backward[t-1, c, s] = p
                    scale += p
                for s in range(states):
                    backward[t-1, c, s] /= scale
    return prob, forward, backward


@njit
def align_packets(y, prediction, variance, valid, refresh, prior, forward, backward):
    """Compare five offsets using a contact-chain likelihood per packet."""
    n = len(y)
    indices = np.empty((n, 4), np.int64)
    scores = np.zeros((n // 32, 4, 5))
    p = np.empty(8)
    logp = np.empty(8)
    for start in range(0, n, 32):
        end = start + 32
        for t in range(start, end):
            indices[t, 0] = t
        for bank in range(1, 4):
            best = -np.inf
            best_offset = 0
            for offset in range(-2, 3):
                score = 0.
                for c in range(bank * 16, (bank + 1) * 16):
                    for s in range(8):
                        p[s] = prior[s] if start == 0 else forward[start-1, c, s]
                    for t in range(start, end):
                        if valid[t, c]:
                            k = t + offset
                            peak = -np.inf
                            for s in range(8):
                                v = variance[k, c, s]
                                delta = y[t, c] - prediction[k, c, s]
                                logp[s] = -.5 * (delta * delta / v + np.log(v))
                                peak = max(peak, logp[s])
                            scale = 0.
                            for s in range(8):
                                p[s] = ((1 - refresh) * p[s] + refresh * prior[s]) * np.exp(logp[s] - peak)
                                scale += p[s]
                            score += peak + np.log(scale)
                            for s in range(8):
                                p[s] /= scale
                        else:
                            for s in range(8):
                                p[s] = (1 - refresh) * p[s] + refresh * prior[s]
                    tail = 0.
                    for s in range(8):
                        tail += p[s] * backward[end-1, c, s]
                    score += np.log(max(tail, 1e-300))
                scores[start // 32, bank, offset+2] = score
                if score > best:
                    best = score
                    best_offset = offset
            for t in range(start, end):
                indices[t, bank] = min(max(t + best_offset, 0), n-1)
    return indices, scores


@njit
def marginal_blocks(chol, n):
    """Selected inverse of the banded precision, restricted to each time."""
    width = chol.shape[0] - 1
    length = chol.shape[1]
    inv = np.zeros_like(chol)
    for i in range(length-1, -1, -1):
        stop = min(length, i + width + 1)
        diag = chol[0, i]
        for j in range(i+1, stop):
            total = 0.
            for k in range(i+1, j):
                total += chol[k-i, i] * inv[j-k, k]
            for k in range(j, stop):
                total += chol[k-i, i] * inv[k-j, j]
            inv[j-i, i] = -total / diag
        total = 0.
        for k in range(i+1, stop):
            total += chol[k-i, i] * inv[k-i, i]
        inv[0, i] = (1. / diag - total) / diag
    cov = np.empty((n, 10, 10))
    for t in range(n):
        for i in range(10):
            for j in range(i, 10):
                value = inv[j-i, 10*t+i]
                cov[t, i, j] = value
                cov[t, j, i] = value
    return cov


@njit
def accumulate(y, weights, indices, lead, precision, rhs):
    """Place observation information at its selected source clock index."""
    for t in range(len(y)):
        for c in range(y.shape[1]):
            k = indices[t, c // 16] * 10
            for s in range(8):
                w = weights[t, c, s]
                if w < 1e-10:
                    continue
                for d in range(10):
                    v = lead[c, s, d] * w
                    rhs[k+d] += v * y[t, c]
                    for j in range(d, 10):
                        precision[j-d, k+d] += v * lead[c, s, j]


def prior_precision(ar, sd):
    n, dims = sd.shape
    info = np.zeros((2 * dims + 1, n, dims))
    v = 1. / sd**2
    a, b = ar.T
    info[0] = v
    info[0, :-1] += a*a * v[1:]
    info[0, :-2] += b*b * v[2:]
    info[dims, :-1] = -a * v[1:]
    info[dims, :-2] += a*b * v[2:]
    info[2*dims, :-2] = -b * v[2:]
    return info.reshape(2*dims+1, n*dims)


def observation_likelihood(residual, variance, noise, valid, correction):
    # Integrate uncertain predictions when assigning contact states. A small
    # expected-log-likelihood component damps ambiguous mixture assignments.
    total = noise + variance
    logp = -.5 * (residual**2 / total + np.log(total))
    if correction:
        expected = -.5 * ((residual**2 + variance) / noise + np.log(noise))
        logp += correction * (expected - logp)
    logp -= logp.max(axis=-1, keepdims=True)
    p = np.exp(np.maximum(logp, -650.))
    p[~valid] = 1.
    return p


def restore(record):
    with threadpool_limits(limits=2, user_api='blas'):
        return infer(record)


def infer(record):
    y = record['y']
    valid = np.isfinite(y)
    y = np.where(valid, y, 0.)
    n = len(y)
    lead = np.ascontiguousarray(record['lead'].transpose(1, 0, 2))
    noise = record['sigma']**2
    refresh, *prior = record['contact']
    prior = np.asarray(prior)
    ar, sd = record['ar'], record['sd']
    base = prior_precision(ar, sd)
    flat_lead = lead.reshape(-1, 10)
    outer = (flat_lead[:, :, None] * flat_lead[:, None, :]).reshape(-1, 100)
    indices = np.broadcast_to(np.arange(n)[:, None], (n, 4)).copy()
    channels = np.arange(64)

    def fit(prob, used, clocks):
        precision = base.copy()
        rhs = np.zeros(n*10)
        weights = np.ascontiguousarray(prob * used[..., None] / noise)
        accumulate(y[:, :used.shape[1]], weights, clocks, lead, precision, rhs)
        chol = cholesky_banded(precision, lower=True, overwrite_ab=True, check_finite=False)
        x = cho_solve_banded((chol, True), rhs, check_finite=False).reshape(n, 10)
        cov = marginal_blocks(chol, n)
        return x, cov, chol

    # Give the intact projection a broad initial error model for the anchor bank.
    prob = np.zeros((n, 16, 8))
    prob[..., 0] = noise[0] / (noise[0] + .16 * np.sum(lead[:16, 0]**2, axis=1))
    x, cov, chol = fit(prob, valid[:, :16], indices)
    for iteration in range(5):
        prediction = (x @ flat_lead[:128].T).reshape(n, 16, 8)
        variance = (cov.reshape(n, 100) @ outer[:128].T).reshape(n, 16, 8)
        p = observation_likelihood(y[:, :16, None] - prediction, np.maximum(variance, 0.),
                                   noise * (1.5 if iteration < 2 else 1.), valid[:, :16], .1)
        prob, _, _ = contact_pass(p, refresh, prior)
        x, cov, chol = fit(prob, valid[:, :16], indices)

    forward = np.broadcast_to(prior, (n, 64, 8)).copy()
    backward = np.ones_like(forward)
    for iteration in range(15):
        prediction = (x @ flat_lead.T).reshape(n, 64, 8)
        variance = np.maximum((cov.reshape(n, 100) @ outer.T).reshape(n, 64, 8), 0.)
        if iteration in (0, 1, 2, 4, 7, 10, 13):
            indices, _ = align_packets(y, prediction, noise + 1.5 * variance, valid,
                                       refresh, prior, forward, backward)
        samples = indices[:, channels // 16]
        residual = y[..., None] - prediction[samples, channels]
        p = observation_likelihood(residual, variance[samples, channels],
                                   noise * (1.35 if iteration == 0 else 1.), valid, .2)
        prob, forward, backward = contact_pass(p, refresh, prior)
        x, cov, chol = fit(prob, valid, indices)

    mean = np.clip(x[:, :8], -32., 32.)
    return mean, prob[..., 0].copy(), (chol, cov)


def propagate(mean, state):
    chol, cov = state
    n = len(mean)
    rng = np.random.default_rng(2045)
    # Back substitution in the transposed Cholesky factor yields full AR histories.
    upper = np.zeros_like(chol)
    for d in range(len(chol)):
        upper[-1-d, d:] = chol[d, :chol.shape[1]-d]
    draws = solve_banded((0, len(chol)-1), upper, rng.normal(size=(n*10, 4)),
                         overwrite_ab=True, check_finite=False).T.reshape(4, n, 10)[..., :8]
    draws = np.concatenate((draws, -draws))
    quantiles = ndtri((np.arange(8) + .5) / 8)
    quantiles /= np.sqrt(np.mean(quantiles**2))
    ranks = draws.argsort(axis=0, kind='stable').argsort(axis=0, kind='stable')
    scale = np.sqrt(np.diagonal(cov, axis1=1, axis2=2)[:, :8])
    scale = np.minimum(scale, (32. - np.abs(mean)) / quantiles[-1])
    return mean[None] + quantiles[ranks] * scale
PY
python3 - <<'PY'
p='circuit.py'
s=open(p).read()
a=s.index('    # Editable receiver starts here')
open(p,'w').write(s[:a]+'''    # Editable receiver starts here
    def restore(self, record):
        """Return the source estimate, contact probabilities and uncertainty state."""
        from receiver import restore
        return restore(record)

    def propagate(self, record, mean, state):
        """Return eight possible source histories with the specified centre."""
        from receiver import propagate
        return propagate(mean, state)
''')
PY

python3 - <<'PY'
p='receiver.py'
s=open(p).read()
i=s.index('\ndef prior_precision')
s=s[:i]+'''
@njit
def cavity_emission(y, valid, x, cov, indices, lead, noise, prob):
    """Predict a voltage after removing its own contribution to the fit."""
    result = np.ones_like(prob)
    v = np.empty((10, 10))
    removed = np.empty(10)
    cavity = np.empty(10)
    for t in range(len(y)):
        for c in range(64):
            if not valid[t, c]:
                continue
            k = indices[t, c // 16]
            v[:, :] = cov[k]
            cavity[:] = x[k]
            for s in range(8):
                w = prob[t, c, s] / noise[s]
                if prob[t, c, s] < 1e-5:
                    continue
                a = lead[c, s]
                projected = 0.
                residual = -y[t, c]
                for i in range(10):
                    z = 0.
                    for j in range(10):
                        z += v[i, j] * a[j]
                    removed[i] = z
                    projected += a[i] * z
                    residual += a[i] * cavity[i]
                rate = w / max(1. - w * projected, .1)
                for i in range(10):
                    cavity[i] += rate * residual * removed[i]
                    for j in range(10):
                        v[i, j] += rate * removed[i] * removed[j]
            peak = -np.inf
            for s in range(8):
                a = lead[c, s]
                residual = -y[t, c]
                variance = noise[s]
                for i in range(10):
                    residual += a[i] * cavity[i]
                    z = 0.
                    for j in range(10):
                        z += v[i, j] * a[j]
                    variance += a[i] * z
                logp = -.5 * (residual * residual / variance + np.log(variance))
                result[t, c, s] = logp
                peak = max(peak, logp)
            for s in range(8):
                result[t, c, s] = np.exp(max(-650., result[t, c, s] - peak))
    return result

''' +s[i:]
s=s.replace('    mean = np.clip(x[:, :8], -32., 32.)\n    return mean, prob[..., 0].copy(), (chol, cov)', '''    for _ in range(4):
        p = cavity_emission(y, valid, x, cov, indices, lead, noise, prob)
        post, _, _ = contact_pass(p, refresh, prior)
        prob = .45 * prob + .55 * post
        x, cov, chol = fit(prob, valid, indices)

    p = cavity_emission(y, valid, x, cov, indices, lead, noise, prob)
    post, _, _ = contact_pass(p, refresh, prior)
    intact = post[..., 0]
    fault = post[..., 1:].sum(axis=-1)
    # The two warning errors are measured separately by contact class.
    # Modestly increase fault odds when the fitted probabilities predict a
    # substantial missed-fault loss and the false-warning budget has room.
    ratio = 1.
    for candidate in (1., 1.25, 1.6, 2., 2.5, 3.2, 4., 5., 6.4):
        healthy = intact / (intact + candidate * fault)
        false_warning = np.sum(intact * (1. - healthy)**2) / max(intact.sum(), 1e-15)
        missed_fault = np.sum(fault * healthy**2) / max(fault.sum(), 1e-15)
        if false_warning / .0495 > missed_fault / .030 and candidate > 1.:
            break
        ratio = candidate
        if missed_fault < .020:
            break
    mean = np.clip(x[:, :8], -32., 32.)
    return mean, intact / (intact + ratio * fault), (chol, cov)''')
open(p,'w').write(s)
PY

sed -i 's/return propagate(mean, state)/return propagate(record, mean, state)/' circuit.py
python3 - <<'PY'
p='receiver.py'
s=open(p).read(); s=s[:s.index('\ndef propagate(')]+'''
def spectral_entropy(transforms):
    power = np.abs(transforms)**2 / (128**2 / 2)
    bands = np.add.reduceat(power[..., :46], [1, 4, 8, 13, 30], axis=-1)
    return .5 * np.log(2*np.pi*np.e * (bands + .01))


def select_histories(mean, deviations, reference, montage):
    """Choose quadrature blocks whose averaged entropy follows the posterior."""
    candidates, paths, n, _ = deviations.shape
    blocks = n // 64 - 2
    if blocks < 2:
        return mean[None] + deviations[0]

    central = mean[64:-64] @ montage.T
    uncertainty = deviations[:, :, 64:-64] @ montage.T
    halves = np.fft.rfft(
        (central + uncertainty).reshape(candidates, paths, blocks, 64, 8),
        n=128, axis=-2,
    ).transpose(2, 0, 1, 4, 3)
    reference_sites = central + reference[:, 64:-64] @ montage.T
    phase = (-1.)**np.arange(65)
    ref_halves = np.fft.rfft(
        reference_sites.reshape(len(reference), blocks, 64, 8), n=128, axis=-2,
    ).transpose(1, 0, 3, 2)
    target = spectral_entropy(ref_halves[:-1] + ref_halves[1:] * phase).mean(axis=1)
    previous = np.zeros(candidates)
    parents = []
    switch_cost = 2e-6 * (1. - np.eye(candidates))
    for block in range(blocks-1):
        transforms = halves[block, :, None] + halves[block+1, None, :] * phase
        estimate = spectral_entropy(transforms).mean(axis=2)
        cost = ((estimate - target[block])**2).mean(axis=(-1, -2))
        cost += previous[:, None] + switch_cost
        parents.append(cost.argmin(axis=0))
        previous = cost.min(axis=0)
    chosen = [previous.argmin()]
    for parent in reversed(parents):
        chosen.append(parent[chosen[-1]])
    chosen = chosen[::-1]
    result = deviations[chosen[0]].copy()
    for block, candidate in enumerate(chosen, start=1):
        start = block * 64
        result[:, start:start+64] = deviations[candidate, :, start:start+64]
    result[:, -64:] = deviations[chosen[-1], :, -64:]
    return mean[None] + result


def propagate(record, mean, state):
    chol, cov = state
    n = len(mean)
    rng = np.random.default_rng(2045)
    # Back substitution in the transposed Cholesky factor yields full AR histories.
    upper = np.zeros_like(chol)
    for d in range(len(chol)):
        upper[-1-d, d:] = chol[d, :chol.shape[1]-d]
    candidates = 8 if n >= 256 else 1
    reference_count = 32 if n >= 256 else 0
    count = 4*candidates + reference_count
    draws = solve_banded((0, len(chol)-1), upper, rng.normal(size=(n*10, count)),
                         overwrite_ab=True, check_finite=False).T.reshape(count, n, 10)[..., :8]
    panel = draws[:4*candidates].reshape(candidates, 4, n, 8)
    panel = np.concatenate((panel, -panel), axis=1)
    quantiles = ndtri((np.arange(8) + .5) / 8)
    quantiles /= np.sqrt(np.mean(quantiles**2))
    ranks = panel.argsort(axis=1, kind='stable').argsort(axis=1, kind='stable')
    scale = np.sqrt(np.diagonal(cov, axis1=1, axis2=2)[:, :8])
    scale = np.minimum(scale, (32. - np.abs(mean)) / quantiles[-1])
    reference = draws[4*candidates:]
    reference = np.concatenate((reference, -reference))
    limit = 32. - np.abs(mean)
    reference = np.clip(reference, -limit, limit)
    return select_histories(mean, quantiles[ranks] * scale, reference, record['montage'])
'''
open(p,'w').write(s)
PY

python3 - <<'PY'
p='receiver.py'
s=open(p).read()
s=s.replace('prior, forward, backward):\n    """Compare five offsets', 'prior, forward, backward, first_bank, last_bank):\n    """Compare five offsets',1)
s=s.replace('    scores = np.zeros((n // 32, 4, 5))\n','').replace('for bank in range(1, 4):','for bank in range(first_bank, last_bank):',1)
s=s.replace('                scores[start // 32, bank, offset+2] = score\n','').replace('    return indices, scores','    return indices')
s=s.replace('            indices, _ = align_packets(y, prediction, noise + 1.5 * variance, valid,\n                                       refresh, prior, forward, backward)', '            indices = align_packets(y, prediction, noise + 1.5 * variance, valid,\n                                    refresh, prior, forward, backward, 1, 4)')
where=s.index('    for _ in range(4):')
s=s[:where]+'''    # Recheck offsets against reconstructions that cannot fit the bank being
    # aligned. This removes the preference for the current offset in the fit.
    checked = indices.copy()
    for bank in range(1, 4):
        excluded = valid.copy()
        excluded[:, bank*16:(bank+1)*16] = False
        other, other_cov, _ = fit(prob, excluded, indices)
        columns = slice(bank*128, (bank+1)*128)
        prediction[:, bank*16:(bank+1)*16] = (other @ flat_lead[columns].T).reshape(n, 16, 8)
        variance[:, bank*16:(bank+1)*16] = np.maximum(
            (other_cov.reshape(n, 100) @ outer[columns].T).reshape(n, 16, 8), 0.)
        aligned = align_packets(y, prediction, noise + variance, valid,
                                refresh, prior, forward, backward, bank, bank+1)
        checked[:, bank] = aligned[:, bank]
    if np.any(indices != checked):
        indices = checked
        samples = indices[:, channels // 16]
        p = observation_likelihood(y[..., None] - prediction[samples, channels],
                                   variance[samples, channels], noise, valid, 0.)
        prob, _, _ = contact_pass(p, refresh, prior)
        x, cov, chol = fit(prob, valid, indices)

'''+s[where:]
open(p,'w').write(s)
PY

python3 - <<'PY'
p='receiver.py'
s=open(p).read()
start=s.index('\ndef prior_precision')
s=s[:start]+'''
@njit
def source_scale(y, valid, x, cov, indices, lead, noise, post):
    """Add the local variance from uncertainty about the contact assignment."""
    extra = np.zeros((len(y), 8))
    first = np.empty(8)
    second = np.empty(8)
    for t in range(len(y)):
        for c in range(64):
            if not valid[t, c] or post[t, c].max() > .9999:
                continue
            k = indices[t, c // 16]
            first[:] = 0.
            second[:] = 0.
            for s in range(8):
                p = post[t, c, s]
                if p < 1e-6:
                    continue
                a = lead[c, s]
                residual = y[t, c]
                for j in range(10):
                    residual -= a[j] * x[k, j]
                for i in range(8):
                    projection = 0.
                    for j in range(10):
                        projection += cov[k, i, j] * a[j]
                    shift = projection * residual / noise[s]
                    first[i] += p * shift
                    second[i] += p * shift * shift
            for i in range(8):
                extra[k, i] += max(0., second[i] - first[i]**2)
    scale = np.empty_like(extra)
    for t in range(len(y)):
        for i in range(8):
            scale[t, i] = np.sqrt(1. + min(.5, extra[t, i] / cov[t, i, i]))
    return scale

''' + s[start:]
s=s.replace('    return mean, intact / (intact + ratio * fault), (chol, cov)', '    inflation = source_scale(y, valid, x, cov, indices, lead, noise, post)\n    return mean, intact / (intact + ratio * fault), (chol, cov, inflation)')
s=s.replace('    chol, cov = state','    chol, cov, inflation = state')
s=s.replace('    panel = draws[:4*candidates]', '    draws = draws * inflation\n    panel = draws[:4*candidates]')
s=s.replace('    scale = np.sqrt(np.diagonal(cov, axis1=1, axis2=2)[:, :8])','    scale = inflation * np.sqrt(np.diagonal(cov, axis1=1, axis2=2)[:, :8])')
open(p,'w').write(s)
PY

python3 - <<'PY'
p='receiver.py'
s=open(p).read()
s=s.replace('def propagate(record, mean, state):\n    chol', 'def propagate(record, mean, state):\n    with threadpool_limits(limits=2, user_api=\'blas\'):\n        return build_histories(mean, state, record[\'montage\'])\n\n\ndef build_histories(mean, state, montage):\n    chol')
s=s.replace("    return select_histories(mean, quantiles[ranks] * scale, reference, record['montage'])","    paths = select_histories(mean, quantiles[ranks] * scale, reference, montage)\n    return np.clip(paths, -32., 32.)")
open(p,'w').write(s)
PY

