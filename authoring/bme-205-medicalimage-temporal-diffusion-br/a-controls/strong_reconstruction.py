import cv2
from threadpoolctl import threadpool_limits

cv2.setNumThreads(1)


def low(im, scale):
    return np.stack([cv2.GaussianBlur(x, (0, 0), scale, borderType=cv2.BORDER_REPLICATE) for x in im])


def gather(ref, coords):
    h, w = ref.shape
    y, x = coords
    inside_y = (y >= 0) & (y <= h - 1)
    inside_x = (x >= 0) & (x <= w - 1)
    y = np.clip(y, 0, h - 1)
    x = np.clip(x, 0, w - 1)
    i = np.minimum(y.astype(np.int32), h - 2)
    j = np.minimum(x.astype(np.int32), w - 2)
    dy = y - i
    dx = x - j
    a, b, c, d = ref[i, j], ref[i, j + 1], ref[i + 1, j], ref[i + 1, j + 1]
    cross = d + a - b - c
    return (
        a + (b - a) * dx + (c - a + cross * dx) * dy,
        (c - a + cross * dx) * inside_y,
        (b - a + cross * dy) * inside_x,
    )


def harmonic(angles, values, precision, tol):
    basis = np.column_stack([np.ones(len(angles)), np.cos(angles), np.sin(angles)])
    data = values.reshape(len(angles), -1)
    weights = precision.copy()
    for _ in range(6):
        coeff = np.linalg.lstsq(weights[:, None] * basis, weights[:, None] * data, rcond=None)[0]
        pred = basis @ coeff
        weights = precision / np.sqrt(1 + np.mean((pred - data) ** 2, axis=1) / tol**2)
    return pred.reshape(values.shape)


def register(case, warp, vessel=None):
    grid, basis = fields(case)
    T, H, W = case["cine"].shape
    sigma = float(case["sigma"])
    ref = case["ref"]
    target = case["cine"] if vessel is None else case["cine"] + vessel
    # Robust coarse registration followed by coupled refinement at native pitch.
    for it in range(9) if vessel is None else range(7, 10):
        stride = 2 if it < 6 else 1
        B = basis[:, ::stride, ::stride].reshape(5, -1)
        coords = grid[:, ::stride, ::stride].reshape(2, -1) + warp @ B
        obs = target[:, ::stride, ::stride]
        current, dy, dx = gather(ref, coords.transpose(1, 0, 2))
        error = current.reshape(obs.shape) - obs
        if it < 4:
            grad = [
                map_coordinates(v, coords.transpose(1, 0, 2), order=1, mode="nearest")
                for v in np.gradient(cv2.GaussianBlur(ref, (0, 0), 1.25))
            ]
            dy, dx = grad
        radius = (4.0 if it < 5 else 2.65) / stride
        r = (error - low(error, radius)).reshape(T, -1)
        if it >= 4:
            dy -= low(dy.reshape(obs.shape), radius).reshape(T, -1)
            dx -= low(dx.reshape(obs.shape), radius).reshape(T, -1)
        s = max(2.7 * sigma, 20.0 - it * 2.5)
        w = 1 / np.maximum(1.0, np.abs(r) / (s * 0.65))
        jac = np.concatenate([dy[:, None] * B, dx[:, None] * B], axis=1)
        jw = jac * w[:, None]
        hess = jw @ jac.transpose(0, 2, 1)
        delta = np.linalg.solve(hess + np.eye(10) * 5, jw @ r[:, :, None])
        warp -= delta.reshape(T, 2, 5)
        if it >= 7:
            resp = case["phase"][:, :1]
            trend = harmonic(np.hstack((resp, 2 * resp)), warp, np.ones(T), 0.08)
            warp += 0.15 * (trend - warp)
        np.clip(warp, -5, 5, out=warp)
    coords = grid.reshape(2, -1) + warp @ basis.reshape(5, -1)
    return gather(ref, coords.transpose(1, 0, 2))[0].reshape(target.shape) - case["cine"]


def matrices(case, scale):
    h, w = case["ref"].shape
    P = response(case)
    dense = P.T.toarray().reshape(-1, h, w)
    filt = dense - low(dense, scale) if scale else dense
    filt[np.abs(filt) < 0.00025] = 0
    support = np.any(filt != 0, axis=0)
    support[1:] |= support[:-1].copy()
    support[:, 1:] |= support[:, :-1].copy()
    pix = np.flatnonzero(support)
    y, x = np.divmod(pix, w)
    taps = []
    padded = np.pad(filt, ((0, 0), (1, 0), (1, 0)))
    for a, b in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        block = padded[:, y + 1 - a, x + 1 - b]
        taps.append(csr_matrix(block.T))
    return P, y, x, taps


def align(data, model):
    # Search absolute translations, with bounded influence of opaque devices.
    shifts = []
    for f, m in zip(data, model):
        score = cv2.matchTemplate(
            np.pad(np.clip(f, -12, 17), (6, 6)).astype("f"), m.astype("f"), cv2.TM_CCORR
        )
        i, j = np.unravel_index(score.argmax(), score.shape)
        shifts.append([i - 6, j - 6])
    return np.array(shifts, dtype=float)


def refine(case, data, shifts, fit, pack, rounds):
    P, y, x, taps = pack
    T, H, W = data.shape
    noise = float(case["sigma"])
    data = np.pad(data, ((0, 0), (8, 8), (8, 8)))
    for it in range(rounds):
        curves, J = fit.signal(True)
        if it == 0:
            model = np.zeros((T, H, W))
            model[:, y, x] = (taps[0] @ curves.T).T
            shifts[:] = align(data[:, 8:-8, 8:-8], model)
        base = np.floor(shifts).astype(int)
        u, v = (shifts - base).T[:, :, None]
        obs = data[np.arange(T)[:, None], y + 8 + base[:, 0, None], x + 8 + base[:, 1, None]]
        a, b, c, d = [(A @ curves.T).T for A in taps]
        dy, dx = b - a + (d + a - b - c) * v, c - a + (d + a - b - c) * u
        error = obs - a - (c - a) * v - dy * u
        s = noise * (3.2 if it < 2 else 2.35)
        weight = 1 / np.maximum(1.0, np.abs(error) / (s * 0.65))
        # Joint normal equations, eliminating two motion parameters per view.
        G = np.stack((dy, dx), axis=1)
        GW = G * weight[:, None, :]
        R = np.linalg.inv(GW @ G.transpose(0, 2, 1) + np.eye(2) * 4)
        dp = (R @ (GW @ error[:, :, None]))[:, :, 0]
        shifts += np.clip(dp, -0.74, 0.74)
        strength = np.sqrt(np.trace(GW @ G.transpose(0, 2, 1), axis1=1, axis2=2) / 2) / noise
        if it >= rounds - 2:
            trend = harmonic(case["phase"], shifts, np.minimum(strength,12.), 0.23)
            dev = shifts - trend
            agree = np.linalg.norm(dev, axis=1)
            precision = strength**2
            blend = precision / (precision + 95.0)
            # Preserve well-supported tracking breaks.
            abrupt = (agree > 0.85) & (strength > 11.0)
            blend[abrupt] = 0.98
            shifts[:] = trend + blend[:, None] * dev
        np.clip(shifts, -6, 6, out=shifts)
        if it == 0:
            continue
        factors = [(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v]
        p = J.shape[-1]
        flat = J.transpose(1, 0, 2).reshape(len(case["tree"]), -1)
        A = sum(
            (tap @ flat).reshape(len(y), T, p).transpose(1, 2, 0) * f[:, None]
            for tap, f in zip(taps, factors)
        )
        A = np.ascontiguousarray(A)
        AT = A.transpose(0, 2, 1)
        cross = GW @ AT
        weighted = A * weight[:, None]
        hess = (weighted @ AT - cross.transpose(0, 2, 1) @ R @ cross).sum(axis=0)
        grad = (weighted @ error[:, :, None] - cross.transpose(0, 2, 1) @ dp[:, :, None]).sum(axis=0)
        fit.update(grad[:, 0], hess, noise)


# These are many small normal equations. Avoid BLAS worker synchronization.
@threadpool_limits.wrap(limits=1, user_api="blas")
def estimate(case, fit):
    transport = fit(case)
    T, H, W = case["cine"].shape
    warp = np.zeros((T, 2, 5))
    shifts = np.zeros((T, 2))
    diff = register(case, warp)
    scale = 2.65
    pack = matrices(case, scale)
    for rounds in (10, 8):
        refine(case, diff - low(diff, scale), shifts, transport, pack, rounds)
        if rounds == 10:
            proj = (pack[0] @ transport.signal().T).T.reshape(T, H, W)
            grid = fields(case)[0]
            vessel = np.array(
                [
                    map_coordinates(v, grid - d[:, None, None], order=1, mode="grid-constant")
                    for v, d in zip(proj, shifts)
                ]
            )
            diff = register(case, warp, vessel)
    return transport.params(), warp, shifts
