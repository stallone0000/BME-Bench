"""Scoring primitives shared by the hidden suite (verifier side only)."""
import numpy as np
import torch

from engine_pristine import reconstruct

N, J = 32, 5
HH = np.clip(np.arange(N)[:, None] + np.arange(J)[None, :] - 2, 0, N - 1)  # (N,J)


def apply_bank(bank, Y):
    """Z[o,i,l] = sum_{j,c} bank[i,l,o,j,c] Y[c,h(i,j),l]."""
    src = Y.transpose(1, 2, 0)[HH]  # (N,J,L,C)
    return np.einsum('ilojc,ijlc->oil', bank, src, optimize=True)


def noise_variance(bank, cov, beta):
    """v[i,l] per the contract, including merged clipped taps and lag correlation."""
    n, L, C = bank.shape[0], bank.shape[1], bank.shape[2]
    v = np.zeros((n, L))
    for i in range(n):
        hs = np.unique(HH[i])
        W = np.stack([bank[i][:, :, HH[i] == h, :].sum(2) for h in hs], 1)  # (L,nh,o,c)
        Wc = np.einsum('lhoc,cd->lhod', W, cov)
        M = np.einsum('lhod,lkod->lhk', Wc, W.conj())  # tr(W_h cov W_k^H)
        acc = np.zeros(L, complex)
        for a, ha in enumerate(hs):
            for b, hb in enumerate(hs):
                if ha >= hb:
                    K = beta ** (ha - hb)
                else:
                    K = np.conj(beta ** (hb - ha))
                acc += K * M[:, a, b]
        v[i] = np.real(acc) / C
    return np.maximum(v, 0.0)


def recon(Z, targets, reference):
    with torch.no_grad():
        out = reconstruct(torch.from_numpy(np.ascontiguousarray(Z)), torch.from_numpy(np.ascontiguousarray(targets)),
                          torch.from_numpy(np.ascontiguousarray(reference)))
    return out.numpy()


def _grad(img):
    return np.stack([img - np.roll(img, 1, 0), img - np.roll(img, 1, 1)])


def rel(u, v):
    return float(np.linalg.norm(u - v) / np.linalg.norm(v))


def score(field, bank, scan, truth):
    M = truth['mask']
    F = truth['F']
    f_err = float(np.sqrt(np.mean(((field - F) ** 2)[:, M])))
    Z = apply_bank(bank, truth['Y'])
    T = truth['T']
    mc = rel(Z, T)
    RZ = recon(Z, scan['targets'], scan['reference'])
    RT = recon(T, scan['targets'], scan['reference'])
    ghost = float(np.linalg.norm((RZ - RT)[~M]) / np.linalg.norm(RT))
    detail = rel(_grad(RZ), _grad(RT))
    v = noise_variance(bank, scan['cov'], scan['beta'])
    ng = float(np.sqrt(v.mean()))
    return dict(field=f_err, multicoil=mc, ghost=ghost, detail=detail, noise=ng,
                max_sqrt_v=float(np.sqrt(v.max())))
