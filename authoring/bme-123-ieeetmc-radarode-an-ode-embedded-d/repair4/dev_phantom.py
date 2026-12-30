import os
import numpy as np
from scipy.ndimage import gaussian_filter1d

FAMILIES = ['Recovery', 'Alternans', 'Reflection', 'Reposition']
SWITCH = ([0, 1, 2, 3, 4], [0, 2], [1, 3], [0, 4])
SEED = int(os.environ.get('PHANTOM_SEED', '910427'))


def groups(i):
    speed = 'Fast' if (i % 40) % 10 < 4 else 'Long'
    density = 'Dense' if i % 2 else 'Sparse'
    return [FAMILIES[i // 40], density, speed, speed + ' ' + density.lower(), 'Pooled']


def reference(rng):
    u = rng.uniform
    t = np.arange(-32, 33)

    def mode():
        w = u(0.43, 0.86, (50, 1))
        a = rng.standard_normal((50, 1))
        x = a * np.cos(t * w + u(-np.pi, np.pi, (50, 1))) * np.exp(-0.5 * (t / u(5.0, 9.0, (50, 1))) ** 2)
        x[:, [0, -1]] = 0.0
        return x / np.linalg.norm(x)

    common = mode()
    k = np.empty((2, 2, 50, 65))
    sign = rng.choice([-1.0, 1.0])
    for b in range(2):
        x = mode() + 0.55 * common
        norm = u(71.0, 76.0)
        k[b, 0] = norm * x / np.linalg.norm(x)
        k[b, 1] = ((-1.0) ** b) * sign * u(0.33, 0.52) * k[b, 0] + 0.46 * norm * mode()
    return k


def session(i, seed=None, motion_mode='standard'):
    root = SEED if seed is None else seed
    rng = np.random.default_rng([root, i])
    u, z = rng.uniform, rng.standard_normal
    fam, idx = divmod(i, 40)
    dense = bool(idx % 2)
    fast = (idx % 10) < 4
    k = reference(rng)
    shift = np.pad(k, ((0, 0),) * 3 + ((1, 1),))
    deriv = 0.5 * (shift[..., :-2] - shift[..., 2:])
    h = np.empty_like(k)
    L = U = 0.0
    phase = u(-np.pi, np.pi)
    for e, banks in enumerate(SWITCH):
        for j in banks:
            sl = np.s_[:, :, 10 * j:10 * j + 10]
            gain = u(0.68, 1.32, (2, 1, 1, 1))
            delay = u(-0.72, 0.72, (2, 1, 1, 1))
            if fam == 3 and j == banks[0]:
                gain[:, 0, 0, 0] = [0.68, 1.32][::1 - 2 * (e % 2)]
                delay[:, 0, 0, 0] = [-0.72, 0.72][::1 - 2 * (j % 2)]
            h[sl] = gain * (k[sl] + delay * deriv[sl])
        rr = u(108.0, 148.0, 11) if fast else u(157.0, 235.0, 11)
        if fam == 0:
            rr.sort()
            if e % 2:
                rr = rr[::-1]
        if fam == 1:
            rr[::2] = 108.0 if fast else 158.0
        first = rng.choice([90.0, 135.0, u(90.0, 135.0)]) if idx % 5 == 0 else u(90.0, 135.0)
        r = np.r_[first, rr].cumsum()
        n = int(np.ceil(r[-1])) + int(rng.integers(125, 160))
        sigma = u(0.38, 2.59, (50, 1))
        load = z((50, 4))
        freq = u(0.005, 0.014)
        amp = u(0.25, 2.0)

        def background(m):
            t = np.arange(m)
            env = 2.875 + 2.325 * np.sin(u(0.003, 0.032, (4, 1)) * t + u(-np.pi, np.pi, (4, 1)))
            motion = gaussian_filter1d(z((4, m)), 1.5, radius=6)
            return (sigma * z((50, m)) + load @ (env * motion)
                    + amp * z((50, 1)) * np.sin(freq * t + u(-np.pi, np.pi)))

        q, x = background(1600), background(n)
        for center, sign in [(1280, 1.0), (1480, -1.0)]:
            win = q[:, center - 32:center + 33]
            for j in banks:
                sl = slice(10 * j, 10 * j + 10)
                win[sl] += 1.2 * (h[0, 0, sl] + sign * h[1, 0, sl])
            m = int(rng.integers(6, 10)) if dense else int(rng.integers(0, 4))
            if m:
                win[rng.choice(50, m, replace=False)] += u(4.0, 8.0) * z((m, 65))

        def add(b, c, a, p_val):
            j = int(c)
            packet = a * (h[b, 0] + p_val * h[b, 1])
            for left, weight in [(j - 32, 1.0 - (c - j)), (j - 31, c - j)]:
                end = min(n, left + 65)
                x[:, left:end] += weight * packet[:, :end - left]

        rows = []
        p = ((-1.0) ** e) * u(0.88, 1.0) if fam == 3 else u(-1.0, 1.0)
        p_phase = u(-np.pi, np.pi)
        p_dir = rng.choice([-1.0, 1.0])
        for l, anchor in enumerate(r):
            if l:
                if motion_mode == 'mixed':
                    kind = (i + e) % 4
                    if kind == 0:
                        dp = u(-0.29, 0.29)
                    elif kind == 1:
                        dp = ((-1.0) ** l) * u(0.22, 0.29)
                    elif kind == 2:
                        dp = p_dir * u(0.08, 0.24) + u(-0.05, 0.05)
                    else:
                        target = np.sin(0.31 * l + p_phase)
                        dp = np.clip(target - p, -0.29, 0.29)
                    p = float(np.clip(p + np.clip(dp, -0.29, 0.29), -1.0, 1.0))
                else:
                    p = float(np.clip(p + u(-0.29, 0.29), -1.0, 1.0))
            t = e * 12 + l
            alt = (-1.0) ** t
            s = 0.46 * np.sin(0.26 * t + phase) + (0.40 * alt if fam == 1 else u(-0.24, 0.24))
            d = 0.50 * np.cos(0.31 * t - phase) - 0.18 * s + u(-0.24, 0.24)
            if fam == 0:
                s += ((-1.0) ** e) * 0.42 * alt * np.exp(-l / 4.5)
            s, d = np.clip([s, d], -1.0, 1.0)
            rows.append([anchor, s, d])
            A = 0.60 * s + 0.30 * L + 0.10 * U
            B = 0.65 * d + 0.23 * U - 0.12 * L
            c = anchor + 15.0 - 5.0 * s + 2.0 * d + 4.0 * L - 3.0 * U
            g = u(0.85, 1.22)
            add(0, c, g * (1.0 + 0.36 * A), p)
            add(1, c + 56.0 + 12.0 * B - 5.0 * A, 0.70 * g * (1.0 - 0.36 * A), p)
            if rng.random() < [0.25, 0.35, 0.85, 0.40][fam]:
                add(0, c + u(43.0, 68.0), u(0.32, 0.82), u(-1.0, 1.0))
            L, U = 0.78 * L + 0.22 * s, 0.61 * U + 0.39 * d

        n_bursts = int(rng.integers(8, 12)) if dense else int(rng.integers(1, 5))
        for j in range(n_bursts):
            start = int(r[j % 12]) + int(rng.integers(-14, 66)) if j % 2 else int(rng.integers(0, n - 40))
            start = max(0, min(n - 41, start))
            x[rng.choice(50, 4, replace=False), start:start + 41] += u(3.0, 6.0) * z((4, 41))
        yield (x, q, k.copy(), 12), np.array(rows)
