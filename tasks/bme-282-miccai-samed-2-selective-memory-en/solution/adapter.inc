from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.special import ndtr

# Deformation relative to the labelled slice, in radial and wall-thickness modes.
I = np.eye(48)
D = np.roll(I, 1, 0) + np.roll(I, -1, 0) - 2 * I
curve = D @ D
rows = np.arange(48)[:, None]
rad = np.arange(48)
shift = np.arange(-18, 19) * 0.5


def smooth(x, weight, alpha, beta):
    return np.linalg.solve(alpha * curve - beta * D + np.diag(weight), weight * x)


def sample(x, at):
    j = np.clip(at, 0, 47)
    k = np.minimum(j.astype(int), 46)
    return x[rows, k] + (j - k) * (x[rows, k + 1] - x[rows, k])


def peaks(edge, center, scale, sigma):
    points = center[:, None] + shift
    amplitude = sample(edge, points)
    ll = np.clip(amplitude / scale, -5, 8) - 0.5 * (shift / sigma) ** 2
    w = np.exp(ll - ll.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    delta = w @ shift
    spread = w @ (shift**2) - delta**2
    snr = np.sum(w * amplitude, axis=1) / scale
    precision = np.clip((snr - 1) / 4, 0.025, 1) / (1 + spread)
    return center + delta, precision


def decode(t, phase, features, hint, history):
    ref = history[0][2].astype(float)
    last = history[min(1, len(history) - 1)][2].astype(float)
    prior = last.copy()
    if len(history) > 2:
        i, p, other, _ = history[2]
        if i == t - 2:
            prior += 0.62 * (last - other)
        elif min(abs(p - phase), 1 - abs(p - phase)) < 0.09:
            prior = 0.55 * prior + 0.45 * other
    # Estimate normal flow from the temporal channel around both surfaces.
    avg = features[1] - 0.5 * features[2]
    grad = np.gradient(avg, axis=1)
    focus = np.exp(-0.5 * ((rad - last[..., None]) / 1.9) ** 2)
    dot = np.sum(focus * grad * features[2], axis=2)
    power = np.sum(focus * grad**2, axis=2)
    vel = -gaussian_filter1d(dot, 1.6, mode="wrap") / (
        0.028 + gaussian_filter1d(power, 1.6, mode="wrap")
    )
    prior = 0.36 * prior + 0.64 * (last + vel)
    guess = prior + 0.2 * np.clip(hint - prior, -5, 5)
    # Frame-wise exposure normalization preserves local brightness gradients.
    raw = features[0].astype(float)
    image = raw * (0.85 / max(np.quantile(raw, 0.9), 1e-8))
    edge = gaussian_filter(image, (0.71, 1.12), order=(0, 1), mode=("wrap", "nearest"))
    alt = gaussian_filter(
        features[1], (0.52, 0.93), order=(0, 1), mode=("wrap", "nearest")
    )
    edge = edge * 0.7 + alt * 0.215
    r0, r1 = ref
    ai, wi = peaks(-edge, guess[0], 0.019, 2.35)
    inner = r0 + smooth(ai - r0, wi + 0.012, 12, 0.14)
    # Convert lumen motion to a first-order outer displacement, then
    # estimate its common offset from recent motion and proposals.
    slope = (inner + r0) / (2 * r1 + (inner - r0) * r0 / r1)
    anchor = r1 + slope * (inner - r0)
    prop = prior[1] + slope * (inner - prior[0])
    # Winsorize proposal errors so swapped rays have limited leverage.
    residual = hint.astype(float) - prior
    drift = np.mean(np.clip(residual[1] - slope * residual[0], -2, 2))
    outer = (
        anchor + 0.25 * (prop - anchor) + 0.47 * np.median(prop - anchor) + 0.22 * drift
    )
    bi, vi = peaks(np.abs(edge), outer, 0.014, 1.45)
    vi /= 1 + ((bi - outer) / 1.55) ** 2
    b = outer + smooth((bi - outer) * vi / (vi + 0.08), vi + 0.08, 22, 0.35)
    z = fit_profile(image, ref, np.stack([inner, b]), prior, drift)
    return project(z), float(7 * (wi.mean() + vi.mean()) - 2)


# The spatial penalty acts on angular variation in relative displacement.
# Its zero-frequency mode is free. A separate temporal term follows the
# estimated change in that mode from one acquisition to the next.
inner_stiffness = 0.4 * curve - 0.012 * D
wall_stiffness = 0.93 * curve - 0.026 * D + 0.004 * (I - 1 / 48)
temporal = 0.0015


def tissue_priors(image, initial):
    # Estimate local receive-adjusted tissue levels from this frame.
    ridge = np.diag([0.45, 0.3, 0.6, 0.6, 0.8])
    center = np.mean(initial, axis=0)
    myo = sample(image, center[:, None] + np.arange(-1, 2)).mean(1)
    blood = sample(image, initial[0, :, None] - np.arange(4, 10)).mean(1)
    ext = sample(image, initial[1, :, None] + np.arange(2, 4)).mean(1)
    distal = sample(image, initial[1, :, None] + np.arange(5, 8)).mean(1)
    levels = np.stack(
        [myo, blood - myo, ext - myo, np.zeros_like(myo), distal - ext], axis=1
    )
    target = gaussian_filter1d(levels, 2.5, axis=0, mode="wrap")
    target[:, 0] = 0.55 * target[:, 0] + 0.45 * np.median(myo)
    target[:, 4] = 0.4 * target[:, 4] + 0.6 * np.median(distal - ext)
    return target, ridge


def fit_profile(image, ref, initial, prior, drift):
    # Variable projection for two blurred steps. Per-ray amplitudes and a
    # radial receive-field slope are nuisance parameters, refit at each step.
    z = initial.copy()
    width = 1.0
    noise = np.median(abs(np.diff(image[:, :9], axis=1)))
    image = gaussian_filter1d(image, 0.68, axis=0, mode="wrap")
    target, ridge = tissue_priors(image, initial)
    reg = (target @ ridge)[:, :, None]
    # The first two surface derivatives are localized Gaussian kernels.
    # A free exterior slope absorbs slower changes outside the transition.
    exterior = np.maximum(rad - initial[1, :, None] - 2, 0) / 3
    ratio = (initial[0] + ref[0]) / (initial[1] + ref[1])
    coupling = wall_stiffness * ratio
    stiffness = np.block(
        [
            [inner_stiffness + ratio[:, None] * coupling, -coupling.T],
            [-coupling, wall_stiffness],
        ]
    )
    # Weak confidence in the external interface increases reliance on
    # memory for bulk displacement relative to the inner contour.
    # Coherent sectors of opposing polarity provide complementary
    # evidence for the common displacement. A single offset of the
    # myocardium level cannot explain both sets of transitions.
    contrast = target[:, 2]
    strength = np.mean(np.abs(contrast))
    opposing = max(0.0, strength - abs(np.mean(contrast)))
    snr = np.hypot(strength, 1.5 * opposing) / max(noise, 0.01)
    w = 0.014 / (1 + (snr / 2.6) ** 6)
    direction = np.r_[-ratio, np.ones(48)]
    bulk = w * np.outer(direction, direction) / 48
    forecast = 0.8 * prior + 0.2 * ref
    forecast[1] += 0.26 * drift
    system = stiffness + temporal * np.eye(96) + bulk
    # Intracavitary signal loss near the border relative to deep blood
    # reduces edge reliability. Use coherent angular evidence.
    inward = sample(image, initial[0, :, None] - np.arange(2, 5)).mean(1)
    deep = sample(image, initial[0, :, None] - np.arange(6, 11)).mean(1)
    drop = gaussian_filter1d(deep - inward, 1, mode="wrap")
    pap = 1 / (1 + (np.maximum(drop, 0) / 0.10) ** 3)
    for _ in range(3):
        dx = (rad - z[0, :, None]) / width
        dy = (rad - z[1, :, None]) / width
        # Reduce leverage from remote structures on either side of the wall.
        window = ndtr((dx + 8) / 2) * ndtr((5 - dy) / 0.8)
        U = np.stack([np.ones_like(dx), ndtr(-dx), ndtr(dy), dx / 10, exterior], 2)
        weight = window
        for sweep in range(2):
            rhs = U.transpose(0, 2, 1) * weight[:, None, :]
            gram = rhs @ U + ridge
            v = np.linalg.solve(gram, rhs @ image[:, :, None] + reg)
            err = image - (U @ v)[:, :, 0]
            if sweep == 0:
                # At the blood-wall transition, dark occlusion is more
                # likely than a positive intensity outlier.
                scale = 0.135 - 0.072 * np.exp(-0.5 * (dx + 0.5) ** 2) * (err < 0)
                weight = window / (1 + (err / scale) ** 2)
        # Freeze the local gain field during the geometric step. Eliminate
        # the linear coefficients with the Schur complement of their Gram block.
        J = np.stack(
            [np.exp(-0.5 * dx**2) * v[:, 1], -np.exp(-0.5 * dy**2) * v[:, 2]], 2
        ) / (width * np.sqrt(2 * np.pi))
        Jt = J.transpose(0, 2, 1) * weight[:, None, :]
        H = Jt @ J - (Jt @ U) @ np.linalg.solve(gram, rhs @ J)
        g = (Jt @ err[:, :, None])[:, :, 0].T
        # Downweight rays where intraluminal tissue obscures the boundary.
        support = np.sum(weight, 1) / np.sum(window, 1)
        confidence = np.clip((support - 0.45) / 0.4, 0.05, 1.0) ** 2
        H[:, 0, 0] *= pap
        H[:, 0, 1] *= pap
        H[:, 1, 0] *= pap
        g[0] *= pap
        H *= confidence[:, None, None]
        g *= confidence
        g += temporal * (prior - z) - (stiffness @ (z - ref).ravel()).reshape(2, 48)
        g -= (bulk @ (z - forecast).ravel()).reshape(2, 48)
        A = system.copy()
        for i in range(2):
            for j in range(2):
                A[rad + 48 * i, rad + 48 * j] += H[:, i, j]
        step = np.linalg.solve(A, g.ravel()).reshape(2, 48)
        z += np.clip(step, -1.2, 1.2)
        # Bound the leverage of a second exterior edge. Estimate the
        # common wall change robustly, preserving coherent expansion.
        change = z[1] - ref[1] - ratio * (z[0] - ref[0])
        deviation = change - np.median(change)
        z[1] -= 0.8 * (deviation - np.clip(deviation, -1., 1.))
    return z


def project(z):
    # The minimum of shifted Lipschitz cones preserves nesting and bounds.
    z[0] = np.clip(z[0], 4, 40.99)
    z[1] = np.clip(z[1], z[0] + 2.005, 43)
    if np.max(np.abs(z - np.roll(z, 1, axis=1))) > 3.99:
        distance = np.abs(rows - rad)
        z = (z[:, None, :] + 3.99 * np.minimum(distance, 48 - distance)).min(axis=2)
    return z
