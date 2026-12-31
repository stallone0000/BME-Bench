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
    U, s, _ = observable_modes(A.tobytes())
    # Estimate lead precision from local curvature before fitting. A loose
    # electrode with high leverage can otherwise mask its own residual.
    hp = np.median(np.abs(np.diff(v, n=2, axis=1)), axis=1)
    relative = hp / (np.median(hp) + 1e-12)
    precision = np.clip(relative, .75, 2.)**-1.5
    precision[relative > 4] = .0001
    design = np.column_stack([U, np.ones(len(v)) / np.sqrt(len(v))])
    weighted = design.T * precision
    gram = weighted @ design
    w = v.copy()
    # Use a smoother preliminary fit to keep isolated spikes from
    # propagating through the high-leverage columns of the projection.
    for ridge, iterations in [(1.e-4, 6), (2.5e-6, 18)]:
        reg = np.diag(np.r_[ridge/s**2, 0.])
        project = np.linalg.solve(gram + reg, weighted)
        H = design @ project
        leverage = np.sqrt(np.maximum(.05, 1 - H.diagonal()))[:, None]
        for iteration in range(iterations):
            fit = H @ w
            residual = v - fit
            if iteration in (0, 4, 10):
                mad = np.median(np.abs(residual), axis=1, keepdims=True) / leverage
                scale = np.median(mad) + 1e-12
                weight = np.minimum(1., 2 * scale / (mad + 1e-12))**2
            limit = 3.5 * scale * leverage
            w = fit + weight * np.clip(residual, -limit, limit)

    # Second-difference smoothing with stronger attenuation in weak modes.
    freq = np.pi * np.arange(w.shape[1]) / w.shape[1]
    penalty = np.clip((.035 / s)**1.5, .2, 45.)
    modes = dct(project[:-1] @ w, norm='ortho')
    modes *= 1 / (1 + penalty[:, None] * (2 - 2*np.cos(freq))**2)
    out = U @ idct(modes, norm='ortho')
    out -= out.mean(axis=0)
    out[:, :6] = out[:, -6:] = 0.
    return out


from functools import lru_cache


@lru_cache(maxsize=8)
def observable_modes(operator):
    A = np.frombuffer(operator, dtype=np.float64).reshape(192, 490)
    U, s, V = np.linalg.svd(A, full_matrices=False)
    keep = s > .001 * s[0]
    return U[:, keep], s[keep], V[keep]
