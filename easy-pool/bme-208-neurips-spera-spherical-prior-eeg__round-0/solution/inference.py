"""Hypothesis selection and Gaussian trajectory inference for bipolar recordings."""
import numpy as np
from scipy.linalg import cholesky_banded, solve_banded, cho_solve_banded


def identify(r, H):
    """Marginalize the hidden contact and start within each acquisition gate."""
    from scipy.special import softmax, logsumexp
    prob, sd, rho = r['fault']
    y, D = r['y'], r['leads']
    B, M, L = y.shape
    cut = M//2
    W = L-int(r['gap'][0])
    starts = L-W+1
    used = np.nonzero(np.any(D != 0, axis=1))[1].reshape(B, -1)
    locations = np.column_stack([used, np.full(B, D.shape[2])])
    A = np.pad(D.transpose(0, 2, 1), ((0, 0), (0, 1), (0, 0)))
    A = A[np.arange(B)[:, None], locations]
    # Time-major covariance, including the unobserved quadratures
    # through the lag kernel. Treat the burst as a view of a full bank.
    lag = np.abs(np.subtract.outer(np.arange(L), np.arange(L)))
    cov = r['decay'][:, None, None]**lag * np.cos(
        np.pi/100 * r['freq'][:, None, None]*lag)
    blocks = np.einsum('bik,bjk,ktl->btilj', H, H, cov, optimize=True)
    base = np.ascontiguousarray(blocks.reshape(B, L*M, L*M))
    diag = np.arange(L*M)
    base[:, diag, diag] += np.tile(r['sigma']**2, L)
    event = sd**2*rho**lag
    idx = np.arange(L*M).reshape(L, M)
    first, last = idx[:, :cut].ravel(), idx[:, cut:].ravel()
    order = np.r_[first, last]
    n = len(first)
    base = np.ascontiguousarray(base[:, order[:, None], order])
    ref = y[:, :cut].transpose(0, 2, 1).reshape(B, n, 1)
    burst = y[:, cut:, :W].transpose(0, 2, 1).reshape(B, -1)
    take = np.arange(burst.shape[1])[None, :] + np.arange(starts)[:, None]*(M-cut)
    joint = np.empty((B, locations.shape[1], starts))
    for j in range(locations.shape[1]):
        a = np.ascontiguousarray(A[:, j, order % M])
        S = base + (a[:, :, None]*a[:, None, :])*event[order[:, None]//M, order//M]
        # Factor the long observed bank once for all possible shifts.
        R = np.linalg.cholesky(S[:, :n, :n])
        rhs = np.concatenate((ref, S[:, :n, n:]), axis=-1)
        v = triangular(R, rhs)
        x, cross = v[:, :, 0], v[:, :, 1:]
        cost = (x*x).sum(-1) + logdet(R)
        conditional = S[:, n:, n:] - cross.transpose(0, 2, 1) @ cross
        residual = burst[:, None] - (x[:, None] @ cross)[:, 0, take]
        lower = np.linalg.cholesky(conditional[:, take[:, :, None], take[:, None, :]])
        w = triangular(lower, residual[..., None])[..., 0]
        joint[:, j] = -.5*(cost[:, None]+(w*w).sum(-1)+logdet(lower))
    joint[:, :-1] += np.log(prob/((1-prob)*used.shape[1]))
    mass = softmax(joint.reshape(B, -1), axis=1).reshape(joint.shape)
    faults = np.zeros((B, D.shape[2]+1))
    faults[np.arange(B)[:, None], locations] = mass.sum(2)
    offset = logsumexp(joint, axis=1).argmax(1)
    best = joint[np.arange(B), :, offset].argmax(1)
    return offset, A[np.arange(B), best], mass.sum(1), faults


def triangular(L, b):
    import torch
    return torch.linalg.solve_triangular(torch.from_numpy(L), torch.from_numpy(b), upper=False).numpy()


def logdet(L):
    return 2*np.log(np.diagonal(L, axis1=-2, axis2=-1)).sum(-1)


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
