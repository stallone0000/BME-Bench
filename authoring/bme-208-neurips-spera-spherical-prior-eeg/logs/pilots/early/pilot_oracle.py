"""Hypothesis selection and Gaussian trajectory inference for bipolar recordings."""
import numpy as np
from scipy.fft import dct
from scipy.linalg import cholesky_banded, solve_banded, cho_solve_banded


def identify(r, H):
    # Project the finite-window mode covariances into a decorrelating basis.
    # Retain their exact diagonal, including boundary leakage.
    prob, sd, rho = r['fault']
    y = r['y']
    B, M, L = y.shape
    U = dct(np.eye(L), norm='ortho', axis=0)
    lag = np.abs(np.subtract.outer(np.arange(L), np.arange(L)))
    cov = r['decay'][:, None, None]**lag * np.cos(
        np.pi/100 * r['freq'][:, None, None]*lag)
    power = np.diagonal(U @ cov @ U.T, axis1=1, axis2=2).T
    strength = np.diag(U @ (sd**2*rho**lag) @ U.T)
    base = (H[:, None]*power[None, :, None, :]) @ H.transpose(0, 2, 1)[:, None]
    base += np.eye(M)*r['sigma'][:, None, :, None]**2
    D = r['leads']
    prec = np.linalg.inv(base)
    proj = D.transpose(0, 2, 1)[:, None] @ prec
    information = (proj * D.transpose(0, 2, 1)[:, None]).sum(-1)
    score = (proj @ (y @ U.T).transpose(0, 2, 1)[..., None])[..., 0]
    scale = 1+strength[None, :, None]*information
    evidence = .5*(strength[None, :, None]*score**2/scale - np.log(scale)).sum(1)
    used = np.any(D != 0, axis=1)
    evidence += np.log(prob/((1-prob)*used.sum(1)))[:, None]
    evidence[~used] = -np.inf
    best = evidence.argmax(1)
    rows = np.arange(B)
    return D[rows, :, best]*(evidence[rows, best] > 0)[:, None]


def trajectory(r, H, contact, draws):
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
    rhs = J.transpose(0, 2, 1) @ (r['y']/r['sigma'][..., None])
    rhs = rhs.transpose(0, 2, 1).reshape(-1).copy()
    diag = np.repeat(J.transpose(0, 2, 1)@J, L, axis=0)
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
    contact = identify(r, H)
    samples = trajectory(r, H, contact, 24)
    gains = np.repeat(r['amp'], r['y'].shape[-1], axis=0)
    clean = (samples*gains[..., None])[:, :G.shape[1]]
    return G @ clean.transpose(2, 1, 0)
