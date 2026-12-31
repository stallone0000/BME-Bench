from scipy.ndimage import gaussian_filter, gaussian_filter1d


def decode(t, phase, features, hint, history):
    grad = gaussian_filter(
        features[0], (0.95, 1.18), order=(0, 1), mode=("wrap", "nearest")
    )
    ref = gaussian_filter1d(hint, 1.4, mode="wrap")
    dist = np.arange(48) - ref[..., None]
    cost = np.stack([grad, -grad]) + 0.003 * dist**2
    r = gaussian_filter1d(cost.argmin(-1).astype(float), 1.45, mode="wrap")
    return project(r), float(np.clip(-cost.min(-1).mean() * 15, -10, 10))


r = np.arange(48)


def project(z):
    # The minimum of shifted Lipschitz cones preserves nesting and bounds.
    z[0] = np.clip(z[0], 4, 40.99)
    z[1] = np.clip(z[1], z[0] + 2.005, 43)
    if np.max(np.abs(z - np.roll(z, 1, axis=1))) > 3.99:
        distance = np.abs(r[:, None] - r)
        z = (z[:, None, :] + 3.99 * np.minimum(distance, 48 - distance)).min(axis=2)
    return z
