import numpy as np
from scipy.optimize import minimize


def panels(ns):
    a, b = np.indices(np.add(ns, 1)).reshape(2, -1)[:, 1:-1] / np.array(ns)[:, None]

    def focus(i, j):
        return np.sqrt(0.01 + np.exp(-24 * ((a - i) ** 2 + (b - j) ** 2)))

    common = [focus(0, 0), focus(0.5, 0), focus(0, 0.5)]
    l = np.array(common + [focus(0.9, 0.25), focus(0.25, 0.9)])
    r = np.array(common + [focus(1, 0), focus(0, 1)])
    return l, r


def transpose(x):
    return x.swapaxes(-1, -2)


def setup(ns, x, r):
    l, h = panels(ns)
    a = x * l[:, :, None] * h[:, None, :]
    norm = np.linalg.norm(a, axis=(1, 2))
    a = a / norm[:, None, None]
    s = (np.linalg.svdvals(a)[:, :r] ** 2).sum(1)
    return l, h, a, s, norm


def prepare(ns, x, r):
    l, h, a, s, norm = setup(ns, x, r)
    s[1:] = (np.linalg.svdvals(a[1:])[:, : 2 * r] ** 2).sum(1)
    return l, h, a, s, norm


def basis(x, r):
    return np.linalg.eigh((x @ transpose(x)).sum(0))[1][:, -r:]


def initialize(x, r, ns, nit=60):
    data = prepare(ns, x, r)
    l, h, a, s, norm = data

    def update(a, k, l):
        gram = k @ transpose(k)
        g = np.einsum("bi,bjk->ijk", l * l, gram)
        d = (l[:, :, None] * (a @ transpose(k))).sum(0)
        return np.linalg.qr(np.linalg.solve(g, d[:, :, None])[:, :, 0])[0]

    def step(a, l, h, u, v, w):
        q = h[:, :, None] * v
        p = l[:, :, None] * u
        b = a - a @ q @ np.linalg.solve(transpose(q) @ q, transpose(q))
        b[0] = a[0] - b[0]
        k = np.linalg.solve(transpose(p) @ p, transpose(p) @ b)
        adj = np.sqrt(w / s)[:, None]
        return update(b * adj[:, :, None], k, l * adj)

    best = np.inf
    for start in [a, a[:1]]:
        u, v = basis(start, r), basis(transpose(start), r)
        w = np.ones(5)
        for j in range(nit):
            e = score(comp([u, v], data)[0])
            if max(e) < best:
                best = max(e)
                result = e, np.stack([u, v])
            if j > 4:
                w *= (e / np.mean(e)) ** (0.4 / (1 + j / 20))
                w /= np.mean(w)
            u = step(a, l, h, u, v, w)
            v = step(transpose(a), h, l, v, u, w)
    return result


# Differentiate the two weighted projectors, including the residual
# terms that do not cancel for a maximum-entry objective.
def comp(z, data):
    l, h, a, s, norm = data
    u, v = z
    p = l[:, :, None] * u
    q = h[:, :, None] * v
    lp = np.linalg.solve(transpose(p) @ p, transpose(p))
    rp = np.linalg.solve(transpose(q) @ q, transpose(q))
    pa = lp @ a
    aq = a @ transpose(rp)
    core = pa @ transpose(rp)
    b = pa - core @ transpose(q)
    d = aq - p @ core
    res = a - p @ pa - d @ transpose(q)
    res[0] = a[0] - p[0] @ core[0] @ q[0].T
    b[0] = core[0] @ q[0].T
    d[0] = p[0] @ core[0]

    def grad(g):
        gl = g - p @ (lp @ g)
        gr = g - (g @ q) @ rp
        rr = res.copy()
        rr[0] = a[0] @ q[0] @ rp[0] - p[0] @ b[0]
        du = gl @ transpose(b) + rr @ (transpose(g) @ transpose(lp))
        rr[0] = p[0] @ pa[0] - p[0] @ b[0]
        dv = transpose(gr) @ d + transpose(rr) @ (g @ transpose(rp))
        return -np.stack(
            [(l[:, :, None] * du).sum(0), (h[:, :, None] * dv).sum(0)]
        ).ravel()

    return res, grad


def score(res):
    m = res.reshape(5, -1) ** 2
    return np.sqrt(m.max(1))


def coupled(x, f, data):
    l, h, a, s, norm = data
    # log sensitivity of background odds
    damp = f[0] ** 2 + 0.01 * np.mean(f[0]) ** 2
    mix = f * f[0] / damp
    mix[0] = 0.0
    c = (x - x[:1] * mix[:, :, None]) * l[:, :, None] * h[:, None, :]
    weight = norm / np.linalg.norm(c, axis=(1, 2))
    other = (
        mix[:, :, None]
        * l[:, :, None]
        * h[:, None, :]
        / (l[0, :, None] * h[0, None, :])
        * (norm[0] / norm)[:, None, None]
    )

    def apply(res):
        return np.stack([res, (res - other * res[:1]) * weight[:, None, None]])

    def backward(g):
        t = g[1] * weight[:, None, None]
        v = g[0] + t
        v[0] -= (other * t).sum(0)
        return v

    return apply, backward


def encode(z, x, data):
    u, v = z
    l, h, _, _, _ = data
    p = l[:, :, None] * u
    q = h[:, :, None] * v
    a = x * l[:, :, None] * h[:, None, :]
    left = np.linalg.pinv(p) @ a
    right = a @ transpose(np.linalg.pinv(q))
    c = left @ transpose(np.linalg.pinv(q))
    du = (right - p @ c) / l[:, :, None]
    dv = (transpose(left) - q @ transpose(c)) / h[:, :, None]
    return u, v, c, du[1:], dv[1:]


def pack(x, f, ns, r):
    data = prepare(ns, x, r)
    l, h, a, s, norm = data
    size = (2, x.shape[1], r)
    _, z = initialize(x, r, ns)
    apply, backward = coupled(x, f, data)

    # Iteratively reweighted least squares on the joint residual tensor.
    # Keep the best supremum loss across all inner and outer iterates.
    best = [np.inf, z]

    def evaluate(flat):
        current = flat.reshape(size)
        res, adjoint = comp(current, data)
        error = apply(res)
        peak = np.max(np.abs(error))
        if peak < best[0]:
            best[:] = peak, current.copy()
        return (weight * error**2).sum(), adjoint(backward(2 * weight * error))

    weight = np.ones((2, 5, x.shape[1], x.shape[1]))
    for i in range(30):
        opt = minimize(
            evaluate,
            z.ravel(),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=30, maxcor=14, ftol=1e-13, gtol=1e-10),
        )
        z = np.linalg.qr(opt.x.reshape(size))[0]
        residual = np.abs(apply(comp(z, data)[0]))
        weight *= np.maximum(residual / residual.max(), 0.02) ** (
            0.85 if i < 10 else 0.55
        )
        weight = weight / weight.max() + 1e-7
    return encode(np.linalg.qr(best[1])[0], x, data)
