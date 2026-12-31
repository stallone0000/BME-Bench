from scipy.signal import butter, sosfilt


def _geometry():
    x = np.eye(32).reshape(2, 16, 32)
    blur = (0.5 * x + x[::-1] + np.roll(x, 1, 1) + np.roll(x, -1, 1)) / 4
    return np.linalg.inv(blur.reshape(32, 32))


_unmix = _geometry()


# Precompute the causal response for the last 72 samples of the buffer.
# Subtract the left endpoint to initialize at a constant prehistory.
_sos = butter(3, 18, btype="highpass", fs=2000, output="sos")
_pass = sosfilt(_sos, np.eye(360), axis=1)[:, -72:].copy()
_pass[0] -= _pass.sum(axis=0)
_blocks = _pass.reshape(5, 72, 72)
_high = np.cos(
    np.pi * (np.arange(72)[:, None] + 0.5) * np.arange(49, 72) / 72
) * np.sqrt(2 / 72)


def describe(emg, envelope):
    filtered = (emg.reshape(32, 5, 72).transpose(1, 0, 2) @ _blocks).sum(axis=0)
    x = _unmix @ filtered
    h = x @ _high
    return np.r_[(x @ x.T / 72).ravel(), np.mean(h * h, axis=1)]
