def excitability(peak, study, state):
    from steering import _inliers, _scatter

    r, t, bias = state
    width = study["width"][:, None, :]
    log_y = np.log(study["measured"]) + np.log(peak) - bias[:, None, :]
    valid = np.isfinite(log_y)

    def total(x):
        return x.sum(axis=(0, 2))

    # Conditional refit at the exact segmented peak. Center the Jacobian
    # within each fiber so a single observed width only updates its level.
    for _ in range(4):
        tau = np.exp(t)[None, :, None]
        slope = tau / (tau + width)
        resid = log_y - np.log1p(tau / width) - r[None, :, None]
        sigma = _scatter(resid[valid])
        resid = np.where(valid, resid, 0.0)
        weight = valid * _inliers(resid, sigma)
        mass = np.maximum(total(weight), 1e-12)
        mean = total(weight * slope) / mass
        centered = slope - mean[None, :, None]
        info = total(weight * centered**2)
        dt = np.divide(
            total(weight * centered * resid),
            info,
            out=np.zeros_like(t),
            where=info > 1e-12,
        )
        new_t = np.clip(t + dt, np.log(15), np.log(1200))
        r = r + total(weight * resid) / mass - mean * (new_t - t)
        t = new_t
    return np.clip(np.exp(r), 0.5, 180), np.clip(np.exp(t), 15, 1200)
