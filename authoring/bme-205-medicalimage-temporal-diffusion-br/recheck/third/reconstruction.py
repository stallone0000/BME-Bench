from functools import lru_cache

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


def register(case, warp, vessel=None, final=False):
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
        if final:
            # With the opaque structures subtracted, use the full gradient
            # information and local detector variance, including near edges.
            r = (error - scatter(error, sigma)).reshape(T, -1)
            level = np.clip(case["cine"].reshape(T, -1) + r, 96.0, 255.0)
            precision = (level / 128.0) ** 1.7
            w = precision / (1 + precision * (r / (4 * sigma)) ** 2)
        else:
            if it < 4:
                grad = [
                    map_coordinates(v, coords.transpose(1, 0, 2), order=1, mode="nearest")
                    for v in np.gradient(cv2.GaussianBlur(ref, (0, 0), 1.25))
                ]
                dy, dx = grad
            radius = (4.0 if it < 5 else 1.45) / stride
            r = (error - low(error, radius)).reshape(T, -1)
            if it >= 4:
                dy -= low(dy.reshape(obs.shape), radius).reshape(T, -1)
                dx -= low(dx.reshape(obs.shape), radius).reshape(T, -1)
            s = max(2.7 * sigma, 20.0 - it * 2.5)
            w = 1 / (1 + (r / s) ** 2)
        jac = np.concatenate([dy[:, None] * B, dx[:, None] * B], axis=1)
        jw = jac * w[:, None]
        hess = jw @ jac.transpose(0, 2, 1)
        rhs = jw @ r[:, :, None]
        if it >= 6:
            # Solve for each frame with a soft phase prior. Image information
            # dominates the prior for well-observed displacement components.
            resp = case["phase"][:, :1]
            trial = warp - np.linalg.solve(hess + np.eye(10) * 5, rhs).reshape(warp.shape)
            trend = harmonic(np.hstack((resp, 2 * resp)), trial, np.ones(T), 0.08)
            trend[:, :, 0] = harmonic(resp, trial[:, :, 0], np.ones(T), 0.08)
            prior = (sigma / np.tile([0.055, 0.034, 0.034, 0.034, 0.034], 2)) ** 2
            hess += np.diag(prior)
            rhs += (warp - trend).reshape(T, 10, 1) * prior[:, None]
        delta = np.linalg.solve(hess + np.eye(10) * 5, rhs)
        warp -= delta.reshape(T, 2, 5)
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
        taps.append(csr_matrix(block.T.astype("f")))
    return P, y, x, taps


def calibrate(data, fit, pack):
    """Reuse projected node correlations across all candidate arrival curves."""
    _, y, x, taps = pack
    operator = taps[0].T.tocsr()
    views = np.pad(np.clip(data, -8, 12).astype("f"), ((0, 0), (6, 6), (6, 6)))
    windows = np.lib.stride_tricks.sliding_window_view(views, (13, 13), axis=(1, 2))
    corr = np.stack([operator @ frame[y, x].reshape(len(y), -1) for frame in windows])
    fit.initialize(corr, (operator @ taps[0]).toarray())


def jump_penalty(distance):
    # A distant alias requires more independent evidence than local jitter.
    return 1.8 + 0.45 * distance**2 + 8 * np.maximum(distance - 3, 0)**2


def align(data, model):
    # Search absolute translations, with bounded influence of opaque devices.
    shifts = []
    for f, m in zip(data, model):
        score = cv2.matchTemplate(
            np.pad(np.clip(f, -6, 8), (6, 6)).astype("f"), m.astype("f"), cv2.TM_CCORR
        )
        i, j = np.unravel_index(score.argmax(), score.shape)
        shifts.append([i - 6, j - 6])
    return np.array(shifts, dtype=float)


def subpixel_search(data, model, taps):
    """Score bilinear shifts over the full motion box on corrected views."""
    # Cross-correlation interpolates linearly, but template energy varies
    # with fractional shift. Compute the latter from the four-tap Gram matrix.
    u, v = np.mgrid[0:1:9j, 0:1:9j].reshape(2, -1)
    weights = np.stack(((1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v), axis=1)
    profiles = np.stack(taps, axis=1)
    energies = np.sum((weights @ (profiles @ profiles.transpose(0, 2, 1))) * weights, axis=2)
    trial = []
    for frame, template, energy in zip(data, model, energies):
        corr = cv2.matchTemplate(np.pad(frame, (6, 6)).astype("f"), template.astype("f"), cv2.TM_CCORR)
        corners = np.stack((corr[:-1, :-1], corr[1:, :-1], corr[:-1, 1:], corr[1:, 1:])).reshape(4, -1)
        score = 2 * (weights @ corners) - energy[:, None]
        frac, pos = np.unravel_index(score.argmax(), score.shape)
        row, col = divmod(pos, corr.shape[1] - 1)
        trial.append((row - 6 + u[frac], col - 6 + v[frac]))
    return np.array(trial)


def cost(offset, data, taps, y, x, scale):
    base = np.floor(offset).astype(int)
    u, v = (offset - base).T[:, :, None]
    a, b, c, d = taps
    e = data[np.arange(len(offset))[:, None], y + 8 + base[:, 0, None], x + 8 + base[:, 1, None]]
    pred = a + (b - a) * u + (c - a) * v + (d + a - b - c) * (u * v)
    return np.sum(np.log1p(((e - pred) / scale) ** 2) - np.log1p((e / scale) ** 2), axis=1)


def refine(case, data, shifts, fit, pack, rounds, wire=None):
    _, y, x, taps = pack
    T, H, W = data.shape
    noise = float(case["sigma"])
    data = np.pad(data, ((0, 0), (8, 8), (8, 8)))
    initialize = wire is None
    if not initialize:
        # Local centerline and taper uncertainty grows with shadow depth.
        variance = np.pad((0.14 * low(wire, 1.1) / noise) ** 2, ((0, 0), (8, 8), (8, 8)))
        level = np.pad(case["cine"], ((0, 0), (8, 8), (8, 8)))
    for it in range(rounds):
        curves, J = fit.signal(True)
        a, b, c, d = [(A @ curves.T).T for A in taps]
        if it == 0:
            model = np.zeros((T, H, W))
            model[:, y, x] = a
            if initialize:
                shifts[:] = align(data[:, 8:-8, 8:-8], model)
            else:
                # A global search on the corrected radiographs can recover
                # weak washout frames lost during high-pass tracking.
                trial = subpixel_search(data[:, 8:-8, 8:-8], model, (a, b, c, d))
                args = data, (a, b, c, d), y, x, noise * 2.8
                distance = np.linalg.norm(trial - shifts, axis=1)
                reset = cost(shifts, *args) - cost(trial, *args) > jump_penalty(distance)
                shifts[reset] = trial[reset]
        base = np.floor(shifts).astype(int)
        u, v = (shifts - base).T[:, :, None]
        idx = np.arange(T)[:, None], y + 8 + base[:, 0, None], x + 8 + base[:, 1, None]
        obs = data[idx]
        dy, dx = b - a + (d + a - b - c) * v, c - a + (d + a - b - c) * u
        error = obs - a - (c - a) * v - dy * u
        s = noise * (3.2 if it < 2 else 2.35)
        if initialize:
            weight = 1 / (1 + (error / s) ** 2)
        else:
            # Use local detector precision without weighting by the raw noise.
            local = np.clip(level[idx] + error, 96, 255)
            invvar = 1 / ((128 / local) ** 1.7 + variance[idx])
            weight = invvar / (1 + invvar * (error / (3.6 * noise)) ** 2)
        # Joint normal equations, eliminating two motion parameters per view.
        G = np.stack((dy, dx), axis=1)
        GW = G * weight[:, None, :]
        R = np.linalg.inv(GW @ G.transpose(0, 2, 1) + np.eye(2) * 4)
        dp = (R @ (GW @ error[:, :, None]))[:, :, 0]
        shifts += np.clip(dp, -0.74, 0.74)
        strength = np.sqrt(np.trace(GW @ G.transpose(0, 2, 1), axis1=1, axis2=2) / 2) / noise
        if it >= 1:
            # Cap leverage of peak frames when extrapolating into washout.
            trial = np.clip(shifts, -6.0, 6.0)
            args = data, (a, b, c, d), y, x, noise * 2.8
            evidence = -cost(trial, *args)
            precision = np.minimum(strength, 12.0)
            if initialize:
                # A strong template with no counterpart in the measured
                # image should have no leverage over the phase trajectory.
                precision *= np.clip(evidence / 50, 0, 1)
            trend = harmonic(case["phase"], trial, precision, 0.19)
            trend = np.clip(trend, -6.0, 6.0)
            dev = shifts - trend
            agree = np.linalg.norm(dev, axis=1)
            info = GW @ G.transpose(0, 2, 1) / noise**2
            # A heavy-tailed jitter prior shrinks weak, near-periodic views
            # while retaining frame-specific detail during rapid motion.
            prior = 400 / (1 + (agree / 0.18) ** 2)
            regularized = np.linalg.solve(
                info + prior[:, None, None] * np.eye(2), info @ dev[:, :, None]
            )[:, :, 0]
            # Preserve well-supported tracking breaks.
            improvement = cost(trend, *args) + evidence
            # The bilinear model can have distinct local minima on opposite
            # sides of an integer shift. Reject even small moves that worsen
            # the image fit relative to the independently predicted position.
            regularized[(agree > 0.45) | (improvement < -0.25)] = 0.0
            # Require evidence over both the phase prediction and a blank view.
            penalty = jump_penalty(agree)
            abrupt = (np.minimum(improvement, evidence) > penalty) & (agree > 0.4)
            regularized[abrupt] = dev[abrupt]
            shifts[:] = trend + regularized
        np.clip(shifts, -6, 6, out=shifts)
        if it == 0 and initialize:
            continue
        factors = [(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v]
        p = J.shape[-1]
        flat = np.ascontiguousarray(J.transpose(1, 0, 2), dtype="f").reshape(len(case["tree"]), -1)
        A = sum(
            (tap @ flat).reshape(len(y), T, p).transpose(1, 2, 0) * f[:, None].astype("f")
            for tap, f in zip(taps, factors)
        )
        A = np.ascontiguousarray(A)
        AT = A.transpose(0, 2, 1)
        cross = GW.astype("f") @ AT
        weighted = A * weight[:, None].astype("f")
        hess = (weighted @ AT - cross.transpose(0, 2, 1) @ R @ cross).sum(axis=0)
        grad = (
            weighted @ error[:, :, None].astype("f") - cross.transpose(0, 2, 1) @ dp[:, :, None]
        ).sum(axis=0)
        fit.update(grad[:, 0], hess, noise)


@lru_cache(maxsize=2)
def scatter_basis(h, w):
    y, x = np.mgrid[-1 : 1 : complex(h), -1 : 1 : complex(w)]
    terms = np.stack([(x**i * y ** (n - i)).ravel() for n in range(7) for i in range(n + 1)])
    return np.linalg.qr(terms.T, mode="reduced")[0].T


def scatter(residual, sigma):
    """Robustly project out broad spatial modes, preserving narrow structures."""
    t, h, w = residual.shape
    basis = scatter_basis(h, w)
    data = residual.reshape(t, -1)
    smooth = data @ basis.T @ basis
    for radius in (3.0, 2.0, 1.8, 1.8):
        error = data - smooth
        clipped = np.clip(error, -radius * sigma, radius * sigma)
        smooth += clipped @ basis.T @ basis
    # Preserve changes in the dominant low-order illumination terms.
    # Average only weak high-frequency modes across adjacent frames.
    coeff = smooth @ basis.T
    coeff[:, 6:] = cv2.GaussianBlur(
        coeff[:, 6:], (1, 7), sigmaX=1.0, sigmaY=1.0, borderType=cv2.BORDER_REPLICATE
    )
    return (coeff @ basis).reshape(residual.shape)


def longitudinal_profile(a, kernel, obs):
    """Split each sample over adjacent bins, including exact half pixels."""
    lower = np.floor(a).astype(int)
    frac = a - lower
    first = lower.min()
    lower -= first

    def accumulate(values):
        left = np.bincount(lower, values * (1 - frac), minlength=lower.max() + 2)
        return left + np.bincount(lower + 1, values * frac)

    mass = accumulate(kernel**2)
    strength = accumulate(kernel * obs) / np.maximum(mass, 0.10)
    return np.arange(len(mass)) + first, strength, mass


def fit_wire(im, x, y, angle, offset, curvature, noise):
    """Robust subpixel centerline, perpendicular width and endpoint support."""
    c, s = np.cos(angle), np.sin(angle)
    along = -x * s + y * c
    across = x * c + y * s
    region = np.abs(across - offset - curvature * (along / 40) ** 2) < 7
    a, b, obs = along[region], across[region], im[region]
    z = a / 40
    basis = np.stack((np.ones_like(z), z, z * z))
    # Fit the difference of a Gaussian ridge and its isotropic low-pass.
    p = np.array([offset, 0.0, curvature, 1.0, max(4 * noise, np.percentile(obs, 96) * 1.45)])
    for k in range(9):
        d = b - p[:3] @ basis
        width, depth = p[3:]
        var = width**2 + 9
        core = np.exp(-0.5 * (d / width) ** 2)
        halo = width / np.sqrt(var) * np.exp(-0.5 * d * d / var)
        kernel = core - halo
        center = depth * d * (core / width**2 - halo / var)
        dw = depth * (
            core * d * d / width**3 - halo * (1 / width - width / var + d * d * width / var**2)
        )
        design = np.vstack((center * basis, dw, kernel))
        err = obs - depth * kernel
        scale = max(2.5 * noise, depth * (0.85 if k < 4 else 0.32))
        weighted = design / (1 + (err / scale) ** 2)
        step = np.linalg.solve(weighted @ design.T + np.eye(5) * 0.1, weighted @ err)
        p += step / max(1.0, abs(step[3]) / 0.35, abs(step[2]) / 2.0)
        p[3] = np.clip(p[3], 0.38, 2.25)
        if p[4] < 3 * noise:
            return None
    # Estimate local support from the matched ridge response. This allows
    # truncated devices without extending them through unobserved anatomy.
    positions, strength, mass = longitudinal_profile(a, kernel, obs)
    supported = (strength > 0.48 * depth) & (mass > 0.25)
    if supported.sum() < min(im.shape) * 0.39 or depth < 4 * noise:
        return None
    # Use a short smoothing window at the ends, keeping the interior flat.
    smooth = np.convolve(
        np.pad(np.clip(strength / depth, 0, 1.1), 3, mode="edge"), np.ones(7) / 7, mode="valid"
    )
    support = np.clip((smooth - 0.1) / 0.8, 0, 1)
    z = along / 40
    distance = across - (p[0] + p[1] * z + p[2] * z * z)
    wire = depth * np.exp(-0.5 * (distance / width) ** 2) * np.interp(along, positions, support)
    # Add a cubic coefficient for the subsequent full-resolution refit.
    return wire, along, across, np.insert(p, 3, 0.0)


def devices(diff, noise):
    """Vote over all line normals, then fit and subtract one shadow at a time."""
    T, H, W = diff.shape
    y, x = np.indices((H, W), dtype=float)
    x -= (W - 1) / 2
    y -= (H - 1) / 2
    angles = np.linspace(0, np.pi, 128, endpoint=False)
    normals = np.column_stack((np.cos(angles), np.sin(angles)))
    radius = int(np.ceil(np.hypot(H, W) / 2)) + 22
    bins = 2 * radius + 1
    wires = np.zeros_like(diff)
    components = [[] for _ in range(T)]
    for i, im in enumerate(diff - low(diff, 3.0)):
        for _ in range(5):
            mask = im > 2.15 * noise
            if mask.sum() < min(H, W) * 0.4:
                break
            # Vote for curved ridges in a local normal/tangent basis.
            points = np.stack((x[mask], y[mask]))
            distance = normals @ points
            square = (normals @ np.stack((y[mask], -x[mask])) / 40) ** 2
            strengths = np.tile(np.minimum(im[mask], 7 * noise), len(angles))
            best = 0
            for curvature in (0.0, -3.0, 3.0, -6.0, 6.0, -9.0, 9.0):
                votes = np.rint(distance - curvature * square).astype(int)
                votes += radius + bins * np.arange(len(angles))[:, None]
                acc = np.bincount(votes.ravel(), strengths, minlength=bins * len(angles)).reshape(
                    -1, bins
                )
                totals = acc[:, 1:-1] + 0.65 * (acc[:, :-2] + acc[:, 2:])
                k, j = np.unravel_index(totals.argmax(), totals.shape)
                if totals[k, j] > best:
                    best = totals[k, j]
                    candidate = angles[k], j + 1 - radius, curvature
            if best < 1.2 * noise * min(H, W):
                break
            fitted = fit_wire(im, x, y, *candidate, noise)
            if fitted is None:
                break
            components[i].append(fitted)
            wire = fitted[0]
            wires[i] += wire
            im -= wire - cv2.GaussianBlur(wire, (0, 0), 3.0, borderType=cv2.BORDER_REPLICATE)
    return wires, components


def polish(diff, wires, components, noise):
    """Refit isolated ridges on unfiltered data after compensating overlap."""
    target = diff - scatter(diff - wires, noise)
    for frame, parts in enumerate(components):
        for wire, along, across, p in parts:
            residual = target[frame] - wires[frame] + wire
            z = along / 40
            region = np.abs(across - p[0] - p[1] * z - p[2] * z * z - p[3] * z**3) < 5
            a, b, obs = along[region], across[region], residual[region]
            z = a / 40
            basis = np.stack((np.ones_like(z), z, z * z, z**3))
            for iteration in range(4):
                # Curved and foreshortened shadows have varying slopes.
                # Measure width along the local normal to the fitted ridge.
                slope = (p[1] + 2 * p[2] * z + 3 * p[3] * z**2) / 40
                norm = np.sqrt(1 + slope**2)
                d = (b - p[:4] @ basis) / norm
                width, depth = p[4:]
                profile = np.exp(-0.5 * (d / width) ** 2)
                positions, strength, _ = longitudinal_profile(a, profile, obs)
                smooth = np.convolve(
                    np.pad(np.clip(strength / depth, 0, 1.1), 4, mode="edge"),
                    np.ones(9) / 9,
                    mode="valid",
                )
                taper = np.clip((smooth - 0.09) / 0.82, 0, 1)
                support = np.interp(a, positions, taper)
                model = depth * profile * support
                if iteration == 3:
                    break
                center = model * d / width**2
                design = np.vstack((center / norm * basis, center * d / width, profile * support))
                err = obs - model
                weighted = design / (1 + (err / (2.6 * noise)) ** 2)
                step = np.linalg.solve(weighted @ design.T + np.diag([1, 1, 1, 12, 1, 1]), weighted @ err)
                p += step
                p[4] = np.clip(p[4], 0.38, 2.25)
                p[5] = max(p[5], noise)
            replacement = np.zeros_like(wire)
            replacement[region] = model
            wires[frame] += replacement - wire
            wire[:] = replacement


def project(case, transport, shifts, P):
    grid = fields(case)[0]
    proj = (P @ transport.signal().T).T.reshape(case["cine"].shape)
    return np.array(
        [
            map_coordinates(v, grid - d[:, None, None], order=1, mode="grid-constant")
            for v, d in zip(proj, shifts)
        ]
    )


def resolve_terminals(case, clean, shifts, transport, raw, wire):
    # Changing the last arrival changes the dispersion law on the entire
    # tree. Compare actual refits across that kink in the objective.
    trials = list(transport.alternate_arrivals(raw[0]))
    if not trials:
        return
    noise = float(case["sigma"])
    local = np.clip(case["cine"], 96, 255)
    variance = (noise * (128 / local) ** 0.85) ** 2 + (0.14 * low(wire, 1.1)) ** 2

    def score():
        residual = project(case, transport, shifts, raw[0]) - clean
        loss = 3.6**2 * np.log1p(residual**2 / (3.6**2 * variance))
        return loss.sum() + np.sum((np.log(transport.p[:-3]) / 0.3) ** 2)

    initial = shifts.copy()
    best = score(), transport.p, initial
    for trial in trials:
        shifts[:] = initial
        transport.p = trial
        refine(case, clean, shifts, transport, raw, 6, wire=wire)
        value = score()
        if value < best[0]:
            best = value, transport.p, shifts.copy()
    _, transport.p, shifts[:] = best


# These are many small normal equations. Avoid BLAS worker synchronization.
@threadpool_limits.wrap(limits=1, user_api="blas")
def estimate(case, fit):
    transport = fit(case)
    T = len(case["time"])
    noise = float(case["sigma"])
    warp = np.zeros((T, 2, 5))
    shifts = np.zeros((T, 2))
    diff = register(case, warp)
    scale = 1.65
    pack = matrices(case, scale)
    filtered = diff - low(diff, scale)
    calibrate(filtered, transport, pack)
    refine(case, filtered, shifts, transport, pack, 7)
    vessel = project(case, transport, shifts, pack[0])
    wire, components = devices(diff - vessel, noise)
    diff = register(case, warp, vessel + wire) - wire
    refine(case, diff - low(diff, scale), shifts, transport, pack, 5)
    raw = matrices(case, 0)
    vessel = project(case, transport, shifts, raw[0])
    polish(diff + wire - vessel, wire, components, noise)
    diff = register(case, warp, vessel + wire, final=True)
    clean = diff - wire - scatter(diff - wire - vessel, noise)
    refine(case, clean, shifts, transport, raw, 5, wire=wire)
    # Update the local shadow fit with the recovered washout trajectory.
    vessel = project(case, transport, shifts, raw[0])
    polish(diff - vessel, wire, components, noise)
    diff = register(case, warp, vessel + wire, final=True)
    clean = diff - wire - scatter(diff - wire - vessel, noise)
    # Large inflow timing errors can take several trust-region steps to
    # resolve. Continue until the predicted kinetics stabilize, refreshing
    # the nuisance estimate when the previous projection is obsolete.
    for _ in range(5):
        previous = transport.signal()
        refine(case, clean, shifts, transport, raw, 3, wire=wire)
        change = np.linalg.norm(transport.signal() - previous)
        if change <= 0.001 * np.linalg.norm(previous):
            break
        vessel = project(case, transport, shifts, raw[0])
        clean = diff - wire - scatter(diff - wire - vessel, noise)
    resolve_terminals(case, clean, shifts, transport, raw, wire)
    return transport.params(), warp, shifts
