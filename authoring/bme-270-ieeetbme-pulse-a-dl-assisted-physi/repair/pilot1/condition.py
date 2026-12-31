def condition(A, y, reference, points):
    from scipy.fft import dct, idct

    # Remove common mode before estimating offsets. Fit the remaining common
    # coefficient jointly, since a spatial median also removes some signal.
    v = y - np.median(y, axis=0)
    t = (np.arange(v.shape[1]) - 2.5) / (v.shape[1] - 6)
    left = np.median(v[:, :6], axis=1, keepdims=True)
    right = np.median(v[:, -6:], axis=1, keepdims=True)
    v -= left + (right - left) * t
    v -= v.mean(axis=0)
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    keep = s > 0.001 * s[0]
    U, s = U[:, keep], s[keep]
    gain = s**2 / (s**2 + 2.5e-6)
    H = (U * gain) @ U.T + 1.0 / len(y)
    leverage = np.sqrt(np.maximum(.05, 1 - H.diagonal()))[:, None]

    # Robust projected fit. Persistent lead errors reduce influence across
    # the beat, while short defects are rejected sample by sample.
    w = v.copy()
    for iteration in range(14):
        fit = H @ w
        residual = v - fit
        if iteration in (0, 3, 7):
            mad = np.median(np.abs(residual), axis=1, keepdims=True) / leverage
            scale = np.median(mad) + 1e-12
            weight = np.minimum(1., 1.5 * scale / (mad + 1e-12))**2
        limit = (5. if iteration < 3 else 3.) * scale * leverage
        w = fit + weight * np.clip(residual, -limit, limit)

    # Second-difference smoothing with stronger attenuation in weak modes.
    freq = np.pi * np.arange(w.shape[1]) / w.shape[1]
    penalty = np.clip((.035 / s)**1.5, .2, 45.)
    modes = dct(U.T @ w, norm='ortho')
    modes *= gain[:, None] / (1 + penalty[:, None] * (2 - 2*np.cos(freq))**2)
    out = U @ idct(modes, norm='ortho')
    out -= out.mean(axis=0)
    out[:, :6] = out[:, -6:] = 0.
    return out
