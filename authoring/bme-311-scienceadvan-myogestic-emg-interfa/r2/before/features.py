def _geometry():
    x = np.eye(32).reshape(2, 16, 32)
    blur = (0.5 * x + x[::-1] + np.roll(x, 1, 1) + np.roll(x, -1, 1)) / 4
    return np.linalg.inv(blur.reshape(32, 32))


_unmix = _geometry()


# Project out smooth baseline wander within the current packet group.
_time = np.linspace(-1, 1, 72)
_trend = np.linalg.qr(np.vander(_time, 4))[0]
_high = np.cos(
    np.pi * (np.arange(72)[:, None] + 0.5) * np.arange(49, 72) / 72
) * np.sqrt(2 / 72)


def describe(emg, envelope):
    x = _unmix @ emg[:, -72:]
    x -= (x @ _trend) @ _trend.T
    h = x @ _high
    return np.r_[(x @ x.T / 72).ravel(), np.mean(h * h, axis=1)]
