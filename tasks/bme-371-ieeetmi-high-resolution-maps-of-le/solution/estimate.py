"""Subject-specific robust kernel reconstruction."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.linalg import cg, LinearOperator
from threadpoolctl import threadpool_limits


def calculate_principal_strains_covariant(Gij, gij, basis):
    E = 0.5 * (gij[..., :2, :2] - Gij[..., :2, :2])
    dual = np.linalg.inv(basis)
    return dual @ E @ dual.swapaxes(-1, -2)


# A single BLAS thread avoids synchronization on many small surface blocks.
@threadpool_limits.wrap(limits=1, user_api="blas")
def reconstruct(case):
    atlas = case["atlas"]
    n = atlas.shape[1]
    h = case["direction"]
    g = np.eye(case["group"].max() + 1)[case["group"]]
    y = case["y"]
    sigma = case["sigma"]
    inv = np.divide(1.0, sigma, where=sigma > 0, out=np.zeros_like(sigma))

    def forward(u):
        m = np.einsum("tnki,tni->tnk", h, u)
        m[:, :, 2] -= np.einsum("tni,tni->tn", h[:, :, 2], np.roll(u, 1, axis=0))
        return m

    def adj(m):
        b = np.einsum("tnki,tnk->tni", h, m)
        b -= np.roll(h[:, :, 2] * m[:, :, 2, None], -1, axis=0)
        return b - b.mean(1, keepdims=True)

    def offsets(m):
        return (((w[:, :, :2] * m[:, :, :2]).sum(2) @ g) / den) @ g.T

    def weight(m):
        m = m.copy()
        m[:, :, :2] -= offsets(m)[:, :, None]
        return w * m

    x = case["points"] * case["spacing"]
    q = x - x.mean(0)
    q /= q.std(0) * np.sqrt(3)
    d2 = cdist(q, q, "sqeuclidean")

    # Kernel basis for vector excursions, late motion, phase delays
    # and regional fractional changes in excursion.
    def kernel(width):
        return np.exp(-0.5 * d2 / width**2)

    matrices = []
    norms = []
    for k, count, precision in [
        (0.30**2 * kernel(0.59), 3, 240),
        (0.19**2 * kernel(0.5), 3, 110),
        (0.52**2 * kernel(0.81) + 0.21, 1, 34),
        (0.17**2 * kernel(0.49) + 0.065, 1, 800),
    ]:
        val, vec = np.linalg.eigh(k)
        select = val > 1e-6
        val = val[select]
        scale = 1 / np.sqrt(1 + precision * val)
        matrices.append((vec[:, select] * (scale * np.sqrt(val)), count))
        norms.extend(np.repeat(scale**2, count))
    blocks = np.cumsum([M.shape[1] * count for M, count in matrices])
    diag = np.r_[norms, 0.002, 0.002]

    def decode(z):
        return np.concatenate(
            [
                M @ b.reshape(-1, c)
                for (M, c), b in zip(matrices, np.split(z[:-2], blocks[:-1]))
            ],
            axis=1,
        )

    def encode(p):
        return np.concatenate(
            [
                (M.T @ b).ravel()
                for (M, c), b in zip(matrices, np.split(p, [3, 6, 7], axis=1))
            ]
        )

    tick = np.arange(20.0)[:, None]
    pulse = np.linalg.norm(atlas.reshape(20, -1), axis=1)
    ref = atlas[pulse.argmax()]
    pulse /= pulse.max()
    # Extra flexibility in the pre-contraction plateau and its timing.
    gate = np.interp(tick[:, 0], [0, 10, 12, 16, 18.5], [0, 0, 1, 1, 0])

    def model(z):
        p = decode(z)
        amp = ref * (1 + p[:, 7:]) + p[:, :3]
        peak = 15 + 0.04 * z[-2]
        width = 1.9
        late = np.exp(-0.5 * ((tick - peak) / width) ** 2)
        idx = tick - p[:, 6]

        def shift(d):
            return np.interp(
                idx + d, np.arange(20), pulse + gate * 0.004 * z[-1], period=20
            )

        def anchor(v):
            return v - v[:1]

        a = anchor(shift(0))
        da = anchor(shift(-0.15) - shift(0.15)) / 0.30
        dl = anchor(late * (tick - peak) / width**2) * 0.04
        dg = anchor(np.interp(idx, np.arange(20), gate, period=20)) * 0.004
        late = anchor(late)
        u = a[:, :, None] * amp + late[:, :, None] * p[:, 3:6]
        return u - u.mean(1, keepdims=True), (
            a,
            amp,
            da,
            late,
            dl[:, :, None] * p[:, 3:6],
            dg[:, :, None] * amp,
        )

    def jvp(z):
        b = decode(z)
        v = (
            a[:, :, None] * (b[:, :3] + ref * b[:, 7:])
            + late[:, :, None] * b[:, 3:6]
            + (da * b[:, 6])[:, :, None] * amp
            + dpeak * z[-2]
            + dgain * z[-1]
        )
        return forward(v - v.mean(1, keepdims=True))

    def transpose(m):
        b = adj(m)
        qa = np.einsum("tni,tn->ni", b, a)
        p = np.column_stack(
            [
                qa,
                np.einsum("tni,t->ni", b, late[:, 0]),
                np.einsum("tni,tn,ni->n", b, da, amp),
                (qa * ref).sum(1),
            ]
        )
        return np.r_[encode(p), (b * dpeak).sum(), (b * dgain).sum()]

    def op(z):
        return transpose(weight(jvp(z))) + diag * z

    z = np.zeros_like(diag)
    w = inv**2
    den = w[:, :, :2].sum(2) @ g + 25
    for cutoff in [5.0, 3.2, 2.6, 2.5, 2.5]:
        u, (a, amp, da, late, dpeak, dgain) = model(z)
        res = y - forward(u)
        w = inv**2 / (
            1 + ((res - offsets(res)[:, :, None] * [1, 1, 0]) * inv / cutoff) ** 4
        )
        den = w[:, :, :2].sum(2) @ g + 25
        delta, _ = cg(
            LinearOperator((z.size, z.size), matvec=op, dtype=float),
            transpose(weight(res)) - diag * z,
            rtol=0.003,
            maxiter=16,
        )
        z += delta
    return model(z)[0] / case["spacing"]
