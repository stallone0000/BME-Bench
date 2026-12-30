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


# Differentiate the two weighted projectors, including the residual
# terms that do not cancel for a maximum-entry objective.
def comp(z, data):
    l, h, a = data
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

    return res, grad, b, transpose(d)


def encode(z, x, data):
    u, v = z
    l, h, _ = data
    p = l[:, :, None] * u
    q = h[:, :, None] * v
    a = x * l[:, :, None] * h[:, None, :]
    left = np.linalg.pinv(p) @ a
    right = a @ transpose(np.linalg.pinv(q))
    c = left @ transpose(np.linalg.pinv(q))
    du = (right - p @ c) / l[:, :, None]
    dv = (transpose(left) - q @ transpose(c)) / h[:, :, None]
    return u, v, c, du[1:], dv[1:]


def pulse(ns, src, p):
    from math import comb

    def pmf(n, f):
        return [comb(n, k) * f**k * (1 - f) ** (n - k) for k in range(n + 1)]

    shape = tuple(n + 1 for n in ns)
    event = np.zeros(shape * 2)
    for ij in np.ndindex(shape):
        freq = ij[src] / ns[src]
        k = ij[1 - src]
        dist = np.convolve(pmf(k, 1 - p * (1 - freq)), pmf(ns[1 - src] - k, p * freq))
        out = list(ij)
        out[1 - src] = slice(None)
        event[tuple(out) + ij] = dist
    return event.reshape(np.prod(shape), -1)[1:-1, 1:-1].copy()


def chain(h, f, pulses):
    y = np.concatenate([h, f[..., None]], axis=2)
    outputs = [y]
    tape = []
    for a in pulses:
        state = a @ y
        y = h[0] @ state
        y[1:] += h[1:] @ state[0]
        y[:, :, -1] += f
        tape.append((a, state))
        outputs.append(y)

    def reverse(g):
        dh = np.zeros_like(h)
        dy = g[-1]
        for i in reversed(range(len(tape))):
            a, state = tape[i]
            dh[0] += (dy @ transpose(state)).sum(axis=0)
            dh[1:] += dy[1:] @ state[0].T
            ds = h[0].T @ dy
            ds[0] += (transpose(h[1:]) @ dy[1:]).sum(axis=0)
            dy = g[i] + a.T @ ds
        return dh + dy[:, :, :-1]

    return np.stack(outputs), reverse


def objective(ns, x, f, l, h):
    pulses = [pulse(ns, i % 2, p) for i, p in enumerate([0.18, 0.32, 0.08, 0.24, 0.4])]
    pulses = pulses[:0]
    truth, _ = chain(x, f, pulses)
    t, b = truth[:, :, :, :-1], truth[:, :, :, -1:]
    mix = (
        b
        * b[:, :1]
        / (b[:, :1] ** 2 + (0.1 * b[:, :1].mean(axis=2, keepdims=True)) ** 2)
    )
    mix[:, 0] = 0
    d = len(x[0])
    weight = l[:, :, None] * h[:, None, :]

    def scale(a):
        return (
            weight
            * np.sqrt(np.arange(1, len(pulses) + 2))[:, None, None, None]
            * d
            / np.linalg.norm(a * weight, axis=(2, 3), keepdims=True)
        )

    w = scale(t)
    contrast = scale(t - mix * t[:, :1])
    contrast[:, 0] = 0
    branch = (
        l[:, :, None]
        * 2
        * np.sqrt(d)
        / np.linalg.norm(b * l[:, :, None], axis=2, keepdims=True)
    )

    def loss(y, power):
        path, back = chain(y, f, pulses)
        err = path - truth
        u = err[:, :, :, :-1]
        parts = [u * w, (u - mix * u[:, :1]) * contrast, err[:, :, :, -1:] * branch]
        scale = max(np.abs(a).max() for a in parts)
        # Normalized even power norm
        normalized = [a / scale for a in parts]
        weights = [a.copy() for a in normalized]
        for _ in range(power.bit_length() - 2):
            for tmp, a in zip(weights, normalized):
                tmp *= tmp * a
        total = sum((a * w).sum() for a, w in zip(normalized, weights))
        value = scale * total ** (1 / power)
        da, db, dc = [g * (value / scale / total) for g in weights]
        g = da * w + db * contrast
        g[:, 0] -= (db * contrast * mix).sum(axis=1)
        return value, back(np.concatenate([g, dc * branch], axis=3))

    return loss


from threadpoolctl import threadpool_limits


@threadpool_limits.wrap(limits=1, user_api="blas")
def pack(x, f, ns, r):
    l, h = panels(ns)
    weight = l[:, :, None] * h[:, None, :]
    norm = np.linalg.norm(x * weight, axis=(1, 2), keepdims=True)
    factor = norm / weight
    data = l, h, x / factor
    # Conservation directions in the two weighted projections
    fixed = [np.linalg.qr(v)[0] for v in ((1 / l**2).T, x[0].sum(0)[:, None])]

    def normalize(z):
        return np.stack(
            [
                np.linalg.qr(np.column_stack([q, a[:, q.shape[1] :]]))[0]
                for q, a in zip(fixed, z)
            ]
        )

    def free(z):
        for q, a in zip(fixed, z):
            a[:, : q.shape[1]] = 0
        return z

    u, _, vt = np.linalg.svd(data[2][0])
    z = normalize(
        np.stack(
            [
                np.roll(u[:, :r] / l[0, :, None], 5, axis=1),
                np.roll(vt[:r].T / h[0, :, None], 1, axis=1),
            ]
        )
    )
    # optimize 1 occurrence(s)
    loss = objective(ns, x, f, l, h)

    def pre(k, w):
        gram = np.einsum("bi,bjk->ijk", w * w, k @ transpose(k))
        return np.linalg.inv(np.linalg.cholesky(gram + 1e-4 * np.eye(r)))

    def move(delta):
        return z + free(np.einsum("abi,abij->abj", delta.reshape(z.shape), M))

    def fun(delta):
        res, grad, *_ = comp(move(delta), data)
        val, dy = loss(x - res * factor, temp)
        g = free(grad(-dy * factor).reshape(z.shape))
        return val, np.einsum("abj,abij->abi", g, M).ravel()

    for temp, steps in [(4, 220), (8, 200), (16, 180), (32, 180), (64, 180)]:
        _, _, b, d = comp(z, data)
        M = np.stack([pre(b, l), pre(d, h)])
        opt = minimize(
            fun,
            np.zeros(z.size),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=steps, maxcor=16, ftol=1e-14),
        )
        z = normalize(move(opt.x))
    return encode(z, x, data)
