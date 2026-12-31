"""Robust joint mesh and periodic temporal bending solver."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.linalg import cg, LinearOperator


def calculate_principal_strains_covariant(Gij, gij, basis):
    E = 0.5 * (gij[..., :2, :2] - Gij[..., :2, :2])
    dual = np.linalg.inv(basis)
    return dual @ E @ dual.swapaxes(-1, -2)


def prior(x, f, atlas):
    # Inverse bending energies on the mesh and cyclic time grid
    n = len(x)
    W = np.zeros((n, n))
    a, b = f.ravel(), np.roll(f, 1, axis=1).ravel()
    W[a, b] = 1 / np.linalg.norm(x[a] - x[b], axis=1) ** 2
    L = np.diag(W.sum(1)) - W
    L /= np.mean(np.diag(L))
    D = 2 * np.eye(20) - np.roll(np.eye(20), 1, 0) - np.roll(np.eye(20), -1, 0)
    s, U = np.linalg.eigh(L)
    t, V = np.linalg.eigh((D.T @ D)[1:, 1:])
    import os

    alpha, beta, gamma = [float(os.getenv(k, v)) for k, v in zip("ABG", (60, 10, 4000))]
    var = 1 / (0.08 + alpha * s**2 + beta * t[:, None] + gamma * s**2 * t[:, None])
    var[:, 0] = 0
    return U, V, var


def reconstruct(case):
    atlas = case["atlas"]
    n = atlas.shape[1]
    h = case["direction"]
    g = np.eye(case["group"].max() + 1)[case["group"]]
    y = case["y"] - np.einsum("tnki,tni->tnk", h, atlas)
    y[:, :, 2] += np.einsum("tni,tni->tn", h[:, :, 2], np.roll(atlas, 1, axis=0))
    sigma = case["sigma"]
    inv = np.divide(1.0, sigma, where=sigma > 0, out=np.zeros_like(sigma))
    U, V, var = prior(case["points"] * case["spacing"], case["faces"], atlas)
    # Whiten with approximate posterior in the separable eigenbasis.
    scale = np.sqrt(var / (1 + 40 * var))
    penalty = 1 - 40 * scale**2

    def decode(z):
        a = z.reshape(19, n, 3) * scale[:, :, None]
        a = (V @ a.reshape(19, -1)).reshape(19, n, 3)
        u = np.zeros_like(atlas)
        u[1:] = (
            (U @ a.transpose(1, 0, 2).reshape(n, -1))
            .reshape(n, 19, 3)
            .transpose(1, 0, 2)
        )
        return u

    def encode(u):
        a = U.T @ u[1:].transpose(1, 0, 2).reshape(n, -1)
        a = V.T @ a.reshape(n, 19, 3).transpose(1, 0, 2).reshape(19, -1)
        return (a.reshape(19, n, 3) * scale[:, :, None]).ravel()

    def forward(u):
        m = np.einsum("tnki,tni->tnk", h, u)
        m[:, :, 2] -= np.einsum("tni,tni->tn", h[:, :, 2], np.roll(u, 1, axis=0))
        return m

    def adj(m):
        b = np.einsum("tnki,tnk->tni", h, m)
        b -= np.roll(h[:, :, 2] * m[:, :, 2, None], -1, axis=0)
        return encode(b)

    def offsets(m):
        return (((w[:, :, :2] * m[:, :, :2]).sum(2) @ g) / den) @ g.T

    def weight(m):
        m = m.copy()
        m[:, :, :2] -= offsets(m)[:, :, None]
        return w * m

    def op(z):
        return (
            adj(weight(forward(decode(z))))
            + (penalty[:, :, None] * z.reshape(19, n, 3)).ravel()
        )

    z = np.zeros(19 * n * 3)
    w = inv**2
    den = w[:, :, :2].sum(2) @ g + 25
    for cutoff in [4.0, 2.7, 2.4, 2.4]:
        res = y - forward(decode(z))
        res[:, :, :2] -= offsets(res)[:, :, None]
        w = inv**2 / (1 + (res * inv / cutoff) ** 4)
        den = w[:, :, :2].sum(2) @ g + 25
        z, _ = cg(
            LinearOperator((z.size, z.size), matvec=op, dtype=float),
            adj(weight(y)),
            x0=z,
            rtol=0.00015,
            maxiter=35,
        )
    u = decode(z) + atlas
    return (u - u.mean(1, keepdims=True)) / case["spacing"]
