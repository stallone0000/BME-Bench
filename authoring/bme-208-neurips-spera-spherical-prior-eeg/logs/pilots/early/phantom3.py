"""Synthetic scalp fields with intermittent oriented contact faults."""
import numpy as np
import torch
from eeg.config import EEGModelConfig
from eeg.spatial import PairwiseLegendreBias

# channels, leads, noise, fault sd, persistence, dropout, ocular, wiring, spectral profile
REGIMES = [
    (20, 11, .10, 1.2, .92, 3, .6, 'chain', 'alpha'),
    (18, 10, .08, 1.6, .80, 4, .8, 'tree', 'mu'),
    (22, 12, .13, 1.9, .98, 4, 1., 'star', 'slow'),
    (21, 10, .12, 1.4, .95, 5, 1.3, 'chain', 'beta'),
    (19, 11, .09, 1.5, .97, 4, 2., 'tree', 'slow'),
    (24, 12, .08, 1.1, .87, 6, 1., 'local', 'alpha'),
    (22, 10, .14, 2., .73, 6, 1.4, 'star', 'mu'),
    (20, 12, .12, 1.5, .9, 3, 1.2, 'local', 'beta'),
    (18, 10, .11, 1.8, .98, 3, 1.7, 'chain', 'mu'),
    (23, 11, .09, 1.3, .84, 5, 1.7, 'local', 'slow'),
    (24, 10, .10, 1.6, .95, 6, .9, 'tree', 'alpha'),
    (21, 12, .12, 1.2, .78, 5, 1.5, 'star', 'beta')
]


def directions(rng, n):
    i = np.arange(n)
    z = 1 - (i+.5)*1.26/n
    az = i*2.399963 + rng.uniform(0, 6.28)
    r = np.sqrt(1-z*z)
    u = np.stack((r*np.cos(az), r*np.sin(az), z), axis=1)
    u += rng.normal(0, .052, u.shape)
    return u / np.linalg.norm(u, axis=1, keepdims=True)


def field_map(xyz, poles, coeff):
    unit = PairwiseLegendreBias(EEGModelConfig()).requires_grad_(False)
    unit.coeff.copy_(torch.tensor(coeff))
    raw = unit(torch.tensor(np.vstack((xyz, poles)))[None])[0, :len(xyz), len(xyz):].double().numpy()
    return (raw - raw.mean(0)) / raw.std(0)


def generate(regime, index, seed):
    rng = np.random.default_rng([seed, regime, index])
    C, M, noise, pop, rho, lost, eog, wiring, band = REGIMES[regime]
    K, P, L = 9, 4, 16
    M -= 3
    pop *= .28
    T = 200*P
    B = T//L
    xyz = directions(rng, C)
    poles = directions(rng, K)
    order = np.arange(9)
    coeff = (2*order+1)*rng.uniform(.52, .72)**order
    G = field_map(xyz, poles, coeff)
    # Smooth vertical and horizontal ocular propagation, before bipolar sensing.
    front = np.exp(2*(xyz[:, 1]-1))
    A = np.stack((front, xyz[:, 0]*front), axis=1)
    A = (A-A.mean(0))/A.std(0)
    f = np.array([2., 5., 7., 9., 11., 13., 17., 23., 34.])
    f += rng.uniform(-.8, .8, K)
    peak = {'slow':4., 'alpha':10., 'mu':13., 'beta':21.}[band]
    rms = .42 + 1.2*np.exp(-.5*((f-peak)/3.5)**2)
    rms /= np.linalg.norm(rms)
    freq = np.r_[f, 1.2, 2.4]
    decay = np.r_[rng.uniform(.94, .993, K), .986, .97]
    theta = 2*np.pi*freq/200
    gain = (.8 + .4*rng.random((B, K))) * rms
    epoch = np.arange(B)
    eyes = .08 + np.exp(-((epoch[:, None]-rng.integers(5, B-5, 2))/3)**2)
    amp = np.column_stack((gain, eyes*eog))
    state = rng.normal(size=(T, K+2, 2))
    turn = decay*np.exp(1j*theta)
    z = state[..., 0]+1j*state[..., 1]
    innovations = np.sqrt(1-decay**2)
    for i in range(1, T):
        z[i] = turn*z[i-1]+innovations*z[i]
    signals = z.real * np.repeat(amp, L, axis=0)
    clean = G @ signals[:, :K].T
    scalp = clean + A @ signals[:, K:].T

    center = xyz[rng.integers(C)]
    off = np.argsort(xyz@center)[-lost:]
    mask = np.zeros((C, P), bool)
    mask[off] = True
    mask[:, rng.integers(P)] = True
    live = np.setdiff1d(np.arange(C), off)
    D = np.zeros((B, M, C))
    sigma = .85*noise*rng.uniform(.7, 1.3, (B, M))
    probability = rng.uniform(.62, .89)
    y = np.empty((B, M, L))
    labels = np.full((B, 2), C)
    for b in range(B):
        if b % 4 == 0:
            contacts = rng.permutation(live)[:M+1]
            for j in range(M):
                if wiring == 'chain':
                    ref = j
                elif wiring == 'tree':
                    ref = rng.integers(j+1)
                elif wiring == 'star':
                    ref = 0
                else:
                    ref = np.argmax(xyz[contacts[:j+1]] @ xyz[contacts[j+1]])
                D[b, j, contacts[[ref, j+1]]] = rng.choice([-1, 1])*np.array([1., -1.])
        else:
            D[b] = D[b-1]
        seg = scalp[:, b*L:(b+1)*L].copy()
        if rng.random() < probability:
            a = rng.normal(size=L)*pop
            for i in range(1, L):
                a[i] = rho*a[i-1] + np.sqrt(1-rho**2)*a[i]
            labels[b, 1] = rng.choice(contacts)
            seg[labels[b, 1]] += a
        y[b] = D[b]@seg + sigma[b, :, None]*rng.normal(size=(M, L))
    # Only the first bank has a packet boundary marker. The other bank
    # records a shorter burst during the same acquisition gate.
    cut = M//2
    gap = 7
    for b in range(B):
        delay = rng.integers(gap+1)
        labels[b, 0] = delay
        y[b, cut:, :L-gap] = y[b, cut:, delay:delay+L-gap].copy()
        y[b, cut:, L-gap:] = 0
    record = dict(gap=np.array([gap], dtype=np.int64), xyz=xyz, poles=poles, coeff=coeff, ocular=A, freq=freq,
                  decay=decay, amp=amp, leads=D, sigma=sigma, y=y, target=mask,
                  fault=np.array([probability, pop, rho]))
    return record, G, clean, labels
