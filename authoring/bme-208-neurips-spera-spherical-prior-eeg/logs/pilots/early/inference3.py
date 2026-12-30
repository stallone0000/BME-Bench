"""Hypothesis selection and Gaussian trajectory inference for bipolar recordings."""
import numpy as np
from scipy.fft import dct
from scipy.linalg import cholesky_banded, solve_banded, cho_solve_banded


def identify(r, H, spatial_only=False):
    # Likelihood over both the burst start and the contact. Evaluate in
    # coordinates where the short temporal covariances are nearly diagonal.
    prob, sd, rho = r['fault']
    y = r['y']
    B, M, L = y.shape
    cut = M//2
    gap = int(r['gap'][0])
    W = L-gap
    lag = np.abs(np.subtract.outer(np.arange(W), np.arange(W)))
    if spatial_only:
        strength, vec = np.linalg.eigh(sd**2*rho**lag)
        U = vec.T
        power = np.ones((W, H.shape[-1]))
    else:
        U = dct(np.eye(W), norm='ortho', axis=0)
        cov = r['decay'][:, None, None]**lag * np.cos(
            np.pi/100 * r['freq'][:, None, None]*lag)
        power = np.diagonal(U @ cov @ U.T, axis1=1, axis2=2).T
        strength = np.diag(U @ (sd**2*rho**lag) @ U.T)
    base = (H[:, None]*power[None, :, None, :]) @ H.transpose(0, 2, 1)[:, None]
    base += np.eye(M)*r['sigma'][:, None, :, None]**2
    D = r['leads']
    prec = np.linalg.inv(base)
    # The reference-only interval changes between hypotheses. Compare the
    # conditional cost of the burst given the simultaneous reference data.
    ref = np.linalg.inv(base[:, :, :cut, :cut])
    data = np.empty((B, gap+1, M, W))
    data[:, :, :cut] = np.lib.stride_tricks.sliding_window_view(
        y[:, :cut], W, axis=-1).transpose(0, 2, 1, 3)
    data[:, :, cut:] = y[:, None, cut:, :W]
    v = (data @ U.T).transpose(0, 3, 2, 1)
    w = prec @ v
    energy = (v*w).sum((1, 2))
    r0 = v[:, :, :cut]
    energy -= (r0*(ref @ r0)).sum((1, 2))
    proj = D.transpose(0, 2, 1)[:, None]
    information = ((proj @ prec) * proj).sum(-1)
    score = proj @ w
    scale = 1+strength[None, :, None]*information
    odds = .5*(strength[None, :, None, None]*score**2/scale[..., None] -
               np.log(scale)[..., None]).sum(1)
    used = np.any(D != 0, axis=1)
    odds += np.log(prob/((1-prob)*used.sum(1)))[:, None, None]
    odds[~used] = -np.inf
    joint = np.concatenate([odds, np.zeros((B, 1, gap+1))], axis=1)
    joint -= .5*energy[:, None]
    from scipy.special import logsumexp
    offset = logsumexp(joint, axis=1).argmax(1)
    rows = np.arange(B)
    best = joint[rows, :, offset].argmax(1)
    contact = np.pad(D, ((0, 0), (0, 0), (0, 1)))[rows, :, best]
    from scipy.special import softmax
    mass = softmax(joint.reshape(B, -1), axis=1).reshape(joint.shape)
    return offset, contact, mass.sum(1), mass.sum(2)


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
    return G @ clean.transpose(2, 1, 0), clock, fault
