"""Hypothesis selection and Gaussian trajectory inference for bipolar recordings."""
import numpy as np
from scipy.fft import dct
from scipy.linalg import cholesky_banded, solve_banded, cho_solve_banded


def identify(r, H):
    # Compute short-window marginals in a decorrelating basis. Every
    # projected variance includes finite-window leakage.
    from scipy.special import softmax, logsumexp
    prob, sd, rho = r['fault']
    y, D = r['y'], r['leads']
    B, M, L = y.shape
    cut = M//2
    W = L-int(r['gap'][0])
    starts = L-W+1

    def model(length, rows):
        lag = np.abs(np.subtract.outer(np.arange(length), np.arange(length)))
        U = dct(np.eye(length), norm='ortho', axis=0)
        cov = r['decay'][:, None, None]**lag * np.cos(
            np.pi/100 * r['freq'][:, None, None]*lag)
        power = np.diagonal(U @ cov @ U.T, axis1=1, axis2=2).T
        strength = np.diag(U @ (sd**2*rho**lag) @ U.T)
        h = H[:, :rows]
        base = (h[:, None]*power[None, :, None, :]) @ h.transpose(0, 2, 1)[:, None]
        base += np.eye(rows)*r['sigma'][:, None, :rows, None]**2
        return U, strength, base

    def evidence(data, strength, base):
        # Include all used electrodes and a final clean hypothesis. Rank-one
        # covariance updates give each alternative's change in log evidence.
        rows = data.shape[2]
        selected = np.nonzero(np.any(D != 0, axis=1))[1].reshape(B, -1)
        proj = D.transpose(0, 2, 1)[np.arange(B)[:, None], selected, :rows][:, None]
        prec = np.linalg.inv(base)
        weighted = prec @ data
        info = ((proj @ prec) * proj).sum(-1)
        score = proj @ weighted
        scale = 1+strength[None, :, None]*info
        gain = .5*(strength[None, :, None, None]*score**2/scale[..., None] -
                   np.log(scale)[..., None]).sum(1)
        return np.pad(gain, ((0, 0), (0, 1), (0, 0)))-.5*(data*weighted).sum((1, 2))[:, None, :]

    # Condition on the complete first bank. Replace the marginal on
    # the overlap by its joint likelihood with the second bank.
    data = np.empty((B, starts, M, W))
    data[:, :, :cut] = np.lib.stride_tricks.sliding_window_view(
        y[:, :cut], W, axis=-1).transpose(0, 2, 1, 3)
    data[:, :, cut:] = y[:, None, cut:, :W]
    U, strength, base = model(W, M)
    v = (data @ U.T).transpose(0, 3, 2, 1)
    joint = evidence(v, strength, base)
    joint -= evidence(v[:, :, :cut], strength, base[:, :, :cut, :cut])
    U, strength, base = model(L, cut)
    joint += evidence((U @ y[:, :cut].transpose(0, 2, 1))[..., None], strength, base)
    joint[:, :-1] += np.log(prob/((1-prob)*(joint.shape[1]-1)))
    selected = np.nonzero(np.any(D != 0, axis=1))[1].reshape(B, -1)
    rows = np.arange(B)
    offset = logsumexp(joint, axis=1).argmax(1)
    best = joint[rows, :, offset].argmax(1)
    locations = np.column_stack([selected, np.full(B, D.shape[2])])
    contact = np.pad(D, ((0, 0), (0, 0), (0, 1)))[rows, :, locations[rows, best]]
    mass = softmax(joint.reshape(B, -1), axis=1).reshape(joint.shape)
    faults = np.zeros((B, D.shape[2]+1))
    faults[rows[:, None], locations] = mass.sum(2)
    return offset, contact, mass.sum(1), faults


def trajectory(r, H, offset, contact, draws):
    # Block Markov precision. The last state restarts at each packet.
    B, M, L = r['y'].shape
    T = B*L
    n = len(r['freq'])
    d = 2*n+1
    _, sd, rho = r['fault']
    a = r['decay']
    c = np.diag(a*np.cos(np.pi*r['freq']/100))
    s = np.diag(a*np.sin(np.pi*r['freq']/100))
    trans = np.block([[c, -s], [s, c]])
    q = 1/(1-np.tile(a, 2)**2)
    # Noise-normalized observation equations (real components and contact).
    J = np.concatenate([H, np.zeros_like(H), sd*contact[..., None]], axis=2)
    J /= r['sigma'][..., None]
    y = r['y'].copy()
    cut = M//2
    width = L-int(r['gap'][0])
    valid = np.zeros((B, L), bool)
    for b, start in enumerate(offset):
        y[b, cut:] = np.roll(y[b, cut:], start, axis=-1)
        valid[b, start:start+width] = True
    rhs = J.transpose(0, 2, 1) @ (y/r['sigma'][..., None])
    rhs = rhs.transpose(0, 2, 1).reshape(-1).copy()
    diag = np.repeat(J.transpose(0, 2, 1)@J, L, axis=0)
    lost = J[:, cut:]
    diag.reshape(B, L, d, d)[:] -= (~valid)[..., None, None]*(lost.transpose(0, 2, 1)@lost)[:, None]
    idx = np.arange(2*n)
    diag[0, idx, idx] += 1
    diag[1:, idx, idx] += q
    diag[:-1, idx, idx] += q-1
    diag[:, -1, -1] += (1+rho**2)/(1-rho**2)
    diag[::L, -1, -1] -= rho**2/(1-rho**2)
    diag[L-1::L, -1, -1] -= rho**2/(1-rho**2)
    # Pack lower band, including the subdiagonal transition blocks.
    w = d+n
    band = np.zeros((w+1, T*d))
    t = np.arange(T)*d
    i, j = np.tril_indices(d)
    band[(i-j)[:, None], j[:, None]+t] = diag[:, i, j].T
    i, j = np.nonzero(trans)
    band[(d+i-j)[:, None], j[:, None]+t[:-1]] = (-q[i]*trans[i, j])[:, None]
    band[d, d-1:-d:d] = -rho/(1-rho**2)
    band[d, d*L-1::d*L] = 0.
    lower = cholesky_banded(band, lower=True, check_finite=False)
    mean = cho_solve_banded((lower, True), rhs, check_finite=False)
    # Correlated posterior perturbations via the transpose triangular solve.
    upper = np.zeros_like(lower)
    for k in range(w+1):
        upper[w-k, k:] = lower[k, :T*d-k]
    eps = np.random.default_rng(721).standard_normal((len(mean), draws//2))
    delta = solve_banded((0, w), upper, eps, check_finite=False)
    samples = mean[:, None]+np.column_stack([delta, -delta])
    return samples.reshape(T, d, draws)[:, :n]


def reconstruct(r, G):
    mapping = np.column_stack([G, r['ocular']])
    H = (r['leads'] @ mapping)*r['amp'][:, None]
    offset, contact, clock, fault = identify(r, H)
    samples = trajectory(r, H, offset, contact, 24)
    gains = np.repeat(r['amp'], r['y'].shape[-1], axis=0)
    clean = (samples*gains[..., None])[:, :G.shape[1]]
    wave = G @ clean.transpose(2, 1, 0)
    # Limit rare excursions without disturbing the common-average constraint.
    wave /= np.maximum(1., np.abs(wave).max(axis=1, keepdims=True)/14.999)
    return wave, clock, fault
