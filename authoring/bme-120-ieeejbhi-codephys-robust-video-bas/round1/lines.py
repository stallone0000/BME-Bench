def coherent(light, camera, drift, w):
    """Denoise well-supported spectral lines in the measured illumination."""
    from scipy.optimize import minimize_scalar
    t = np.arange(len(w)) * (2*np.pi/30)
    osc = np.column_stack([t, t])
    def eval_line(f):
        basis = np.column_stack([drift, camera @ np.cos(osc * f + [0, np.pi/2])])
        coef = np.linalg.solve((basis.T * w) @ basis + 1e-5*np.eye(basis.shape[1]),
                               (basis.T * w) @ y)
        fit = basis @ coef
        return np.sum(w * (fit-y)**2), fit

    result = []
    for y in light.T:
        high = y - drift @ np.linalg.lstsq(drift * w[:,None], y*w,rcond=None)[0]
        freq = np.argmax(abs(np.fft.rfft(high * w, n=3000))[45:375]) + 45
        bounds = ((freq-7)/100, (freq+7)/100)
        best = minimize_scalar(lambda f: eval_line(f)[0],bounds=bounds,method='bounded')
        loss, pred = eval_line(best.x)
        strength = np.clip(1 - loss / max((w*high**2).sum(), 1.e-8), 0., 1.)
        result.append(y + min(1., 1.6 * strength) * (pred-y))
    return np.array(result).T


