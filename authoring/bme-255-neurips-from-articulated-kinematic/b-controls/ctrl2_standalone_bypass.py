# Control 2: standalone-bypass (ignores upstream stereo/landmarks geometry, smooths raw encoder only)
def _clip_bounds(x):
    y = np.asarray(x, dtype=np.float64).copy()
    y[:, 0] = np.clip(y[:, 0], -40.0, 40.0)
    y[:, 1] = np.clip(y[:, 1], -40.0, 40.0)
    y[:, 2] = np.clip(y[:, 2], 50.0, 125.0)
    rn = np.linalg.norm(y[:, 3:6], axis=1, keepdims=True)
    y[:, 3:6] = np.where(rn > 2.5, y[:, 3:6] * (2.5 / np.maximum(rn, 1e-12)), y[:, 3:6])
    y[:, 6] = np.clip(y[:, 6], -1.2, 1.2)
    y[:, 7] = np.clip(y[:, 7], 0.0, 0.8)
    y[:, 8] = np.clip(y[:, 8], 0.0, 0.8)
    return y


def reconstruct(pixels, enc, f, baseline, sigma):
    T = pixels.shape[0]
    x = enc[3 : 3 + T].astype(np.float64, copy=True)
    # Mild 3-tap smoothing without using stereo observations at all
    if T >= 3:
        x[1:-1] = 0.25 * x[:-2] + 0.5 * x[1:-1] + 0.25 * x[2:]
    return _clip_bounds(x)
