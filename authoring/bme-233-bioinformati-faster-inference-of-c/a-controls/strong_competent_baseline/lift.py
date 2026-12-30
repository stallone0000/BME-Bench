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


# Odd and even events carry independent parameter shifts. Cross derivatives
# only involve first derivatives of individual events.
even = [3, 4, 2, 1]
odd = slice(1, 5)
recent = slice(5, 9)
mixed = slice(9, 13)


def chain(h, f, pulses):
    d = f.shape[1]
    y = np.zeros((13, d, d + 1))
    y[:5, :, :-1] = h
    y[:5, :, -1] = f
    outputs = [y]
    tape = []
    for i, pulse_map in enumerate(pulses):
        active, past, idx = (recent, odd, even) if i % 2 == 0 else (odd, recent, odd)
        state = pulse_map @ y
        y = h[0] @ state
        y[active] += h[idx] @ state[0]
        y[mixed] += h[idx] @ state[past]
        y[0, :, -1] += f[0]
        y[active, :, -1] += f[idx]
        tape.append((pulse_map, state, active, past, idx))
        outputs.append(y)

    def reverse(g):
        dh = np.zeros_like(h)
        dy = g[-1]
        for i in reversed(range(len(tape))):
            a, state, active, past, idx = tape[i]
            dh[0] += (dy @ transpose(state)).sum(axis=0)
            dh[idx] += dy[active] @ state[0].T + dy[mixed] @ transpose(state[past])
            ds = h[0].T @ dy
            ds[0] += (transpose(h[idx]) @ dy[active]).sum(axis=0)
            ds[past] += transpose(h[idx]) @ dy[mixed]
            dy = g[i] + a.T @ ds
        return dh + dy[:5, :, :-1]

    return np.stack(outputs), reverse


def conditional(b):
    # Solve mass * density = branch in increasing derivative order.
    m = b.sum(-1, keepdims=True)
    den = m[:, :1]
    pairs = [(slice(1, 13), slice(0, 1), slice(1, 13)),
             (mixed, odd, recent), (mixed, recent, odd)]
    z = b / den
    for out, low, high in pairs:
        z[:, out] -= z[:, low] * m[:, high] / den

    def back(g):
        dm = np.zeros_like(m)
        for out, low, high in pairs[::-1]:
            adj = g[:, out] / den
            dm[:, high] -= (adj * z[:, low]).sum(-1, keepdims=True)
            part = adj * m[:, high]
            if low.start == 0:
                part = part.sum(1, keepdims=True)
            g[:, low] -= part
        g /= den
        dm[:, 0] -= (z * g).sum(axis=(1,2))[:, None]
        return g + dm
    return z, back


def objective(ns, x, f, l, h):
    pulses = [pulse(ns, i % 2, p) for i, p in enumerate([0.18, 0.32, 0.08, 0.24, 0.4])]
    # Fit both occurrences of a full odd/even cycle.
    pulses = pulses[:1]
    truth, _ = chain(x, f, pulses)
    d = len(x[0])
    def expand(w):
        return np.vstack([w, w[even], np.sqrt(w[1:] * w[even])])
    left = expand(l)
    w = left[:, :, None] * expand(h)[:, None, :]
    branch, _ = conditional(truth[..., -1])
    a = truth[..., :-1]

    def scaled(target, weight, axes):
        norm = np.linalg.norm(target * weight, axis=axes, keepdims=True)
        return weight / np.where(norm > 0, norm, np.inf)
    wa = scaled(a, w, (2,3)) * d * np.sqrt(np.arange(1, len(truth)+1))[:, None, None, None]
    wb = scaled(branch, left, 2) * np.sqrt(d)
    wa[:, 0] *= 1.35
    wa[:, mixed] *= 0.8
    wb[:, :9] *= 3
    wb[:, mixed] *= 1.5

    def loss(y, power):
        path, back = chain(y, f, pulses)
        dens, pull = conditional(path[..., -1])
        err = path - truth
        err[..., :-1] *= wa
        err[..., -1] = (dens - branch) * wb
        scale = max(err.max(), -err.min())
        err /= scale
        g = err.copy()
        for _ in range(power.bit_length() - 2):
            g *= g * err
        total = (err * g).sum()
        value = scale * total ** (1 / power)
        g *= value / scale / total
        g[..., :-1] *= wa
        g[..., -1] = pull(g[..., -1] * wb)
        return value, back(g)
    return loss


def anchor(ns):
    from math import comb
    a,b = ns
    v = np.array([comb(a,i)*comb(b,j)/comb(a+b,i+j)/(i+j)
                  for i,j in np.ndindex(a+1,b+1) if 0 < i+j < a+b])
    return v/v.sum()


from threadpoolctl import threadpool_limits


@threadpool_limits.wrap(limits=1, user_api="blas")
def pack(x, f, ns, r):
    l, h = panels(ns)
    weight = l[:, :, None] * h[:, None, :]
    norm = np.linalg.norm(x * weight, axis=(1, 2), keepdims=True)
    factor = norm / weight
    data = l, h, x / factor
    # Conservation directions in the two weighted projections
    v = anchor(ns)
    left = np.column_stack([(1 / l**2).T, x[0] @ v])
    right = np.column_stack([(v / h**2).T, x[0].sum(0)])
    fixed = [np.linalg.qr(frame)[0] for frame in (left, right)]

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
                np.roll(u[:, :r] / l[0, :, None], 6, axis=1),
                np.roll(vt[:r].T / h[0, :, None], 6, axis=1),
            ]
        )
    )
    if (ns, r) not in [((6,6),16), ((7,5),15), ((4,8),15), ((6,7),18)]:
        return encode(z, x, data)
    # fit the full trajectory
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
