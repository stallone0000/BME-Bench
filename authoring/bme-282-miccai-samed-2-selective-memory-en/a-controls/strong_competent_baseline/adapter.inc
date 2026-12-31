import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.special import softmax

eye = np.eye(48)
lap = 2 * eye - np.roll(eye, 1, 0) - np.roll(eye, -1, 0)
bending = lap @ lap
r = np.arange(48)


# Coupled active contours with edge posteriors, motion prediction, robust
# data weights, a local thickness target, and periodic bending stiffness.
def decode(t, phase, features, hint, history):
    base = history[0][2].astype(float)
    prior = history[min(len(history) - 1, 1)][2].astype(float)
    if len(history) > 2:
        i, p, x, c = history[2]
        if i == t - 2:
            prior += 0.65 * (prior - x)
        elif abs(phase - p) < 0.10 or abs(phase - p) > 0.90:
            prior = 0.55 * prior + 0.45 * x
    last = history[min(len(history) - 1, 1)][2].astype(float)
    gradient = np.gradient(features[1] - 0.5 * features[2], axis=1)
    wflow = np.exp(-0.5 * ((r - last[..., None]) / 2) ** 2)

    def pool(x):
        return gaussian_filter1d((wflow * x).sum(-1), 1.5, mode="wrap")

    flow = -pool(gradient * features[2]) / (0.025 + pool(gradient**2))
    prior = 0.5 * (prior + last + flow)
    guide = prior + 0.22 * gaussian_filter1d(
        np.clip(hint - prior, -5, 5), 1.6, mode="wrap"
    )
    image = features[0] * (0.85 / max(1e-8, np.quantile(features[0], 0.9)))
    radius = guide.copy()
    for blur, scale in [(1.4, 1.9), (1.1, 1.35), (0.86, 1.0)]:
        grad = gaussian_filter(
            image, (0.85, blur), order=(0, 1), mode=("wrap", "nearest")
        )
        response = np.stack([-grad / 0.020, abs(grad) / 0.016])
        # First localize blood, then exclude the same edge from the outer
        # search. Propagate the scale-dependent displacement to both walls.
        inner = softmax(response[0] - .5*((r-radius[0,:,None])/scale)**2, axis=1)
        lumen = inner @ r
        anatomy = base[1] + (lumen-base[0]) * base[0]/base[1]
        center = .4*anatomy + .6*(radius[1]+.7*(lumen-radius[0]))
        beyond = r - lumen[:,None]
        score = np.minimum(response[1], 7.) - .5*((r-center[:,None])/(.8*scale))**2
        outer = softmax(np.where(beyond > 2.5, score, -1e6), axis=1)
        p = np.stack([inner, outer])
        target = p @ r
        conf = np.clip((p * response).sum(-1) / 5, 0.03, 1)
        conf /= 1 + 0.35 * ((target - radius) ** 2 + p @ (r**2) - target**2)
        # Smooth the thickness change while letting the mean follow motion.
        thickness = gaussian_filter1d(guide[1] - guide[0], 2, mode="wrap")
        thickness = .55*(anatomy-lumen) + .45*thickness
        w = 0.18
        blocks = [4 * bending + 0.16 * lap + np.diag(row + 0.025 + w) for row in conf]
        system = np.block([[blocks[0], -w * eye], [-w * eye, blocks[1]]])
        rhs = conf * (target - base) + 0.025 * (guide - base)
        diff = thickness - (base[1] - base[0])
        rhs += w * np.stack([-diff, diff])
        radius = base + np.linalg.solve(system, rhs.ravel()).reshape(2, 48)
    return project(radius), float(6 * conf.mean() - 1)


def project(z):
    # The minimum of shifted Lipschitz cones preserves nesting and bounds.
    z[0] = np.clip(z[0], 4, 40.99)
    z[1] = np.clip(z[1], z[0] + 2.005, 43)
    if np.max(np.abs(z - np.roll(z, 1, axis=1))) > 3.99:
        distance = np.abs(r[:, None] - r)
        z = (z[:, None, :] + 3.99 * np.minimum(distance, 48 - distance)).min(axis=2)
    return z
