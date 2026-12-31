def _noise_variance(total):
    # Start with residual energy per retained degree of freedom. For white
    # noise, the diagonal of P P.T is diag(P) for an orthogonal projector.
    # At most five sources are present. Use the next eigenvalue as a
    # noise reference so dormant modes never force a cut through a tied
    # noise eigenspace. Refine the rank after whitening below.
    values, vectors = np.linalg.eigh(total)
    rank = np.count_nonzero(values[-5:] > 1.8 * values[-6])
    complement = vectors[:, :len(values) - rank]
    proj = complement @ complement.T
    variance = np.diag(proj @ total @ proj) / np.maximum(np.diag(proj), .1)
    variance = np.maximum(variance, .01)

    # Refine in whitened coordinates. Only remove resolved factors, so a
    # dormant source doesn't cause a detector noise mode to be subtracted.
    for _ in range(5):
        scale = np.sqrt(variance)
        white = total / np.outer(scale, scale)
        values, vectors = np.linalg.eigh(white)
        rank = np.count_nonzero(values[-5:] > 1.8)
        if not rank:
            return np.maximum(np.diag(total), .01)
        # Subtract the fitted common variance, retaining one noise unit
        # along each active whitened direction (diagonal FA update).
        loadings = scale[:, None] * vectors[:, -rank:]
        common = loadings**2 @ (values[-rank:] - 1).clip(min=0)
        variance = np.maximum(np.diag(total) - common, .01)
    return variance


def observations(video, memory):
    from scipy.fft import dct
    x = video.reshape(len(video), -1)
    total = x.T @ x / len(x)
    fingerprint = np.log(_noise_variance(total))
    bank = memory.setdefault('bank', [])

    def distance(item):
        # Project into the *stored* whitening system. A returning camera
        # need only excite a subset of the previously observed directions.
        white = x / item['scale']
        basis = item['basis']
        residual = white - (white @ basis) @ basis.T
        mismatch = np.mean(np.abs(item['log_var'] - fingerprint))
        return mismatch + .55 * max(0., np.mean(residual**2) - .95)

    # Resolve equal scores by insertion order and project each clip only once.
    scores = [distance(item) for item in bank]
    index = min(range(len(bank)), key=scores.__getitem__, default=None)
    if index is not None and scores[index] <= .38:
        best = bank[index]
    else:
        best = dict(log_var=fingerprint.copy(), total=total.copy(), spectra=[])
        # Retain only the active camera after a change point.
        bank[:] = [best]

    f = dct(x, axis=0, norm='ortho')
    spectra = best['spectra']
    spectra.append(f)
    # Keep all earlier excitations and update the basis and its coordinates
    # together. The initial calibration observes all four interferences.
    best['log_var'] += (fingerprint - best['log_var']) / len(spectra)
    best['total'] += (total - best['total']) / len(spectra)
    scale = best['scale'] = np.exp(.5 * best['log_var'])
    best['basis'] = np.linalg.eigh(best['total'] / np.outer(scale, scale))[1][:, -5:]

    hi = np.vstack([f[:11], f[130:]])
    cov = hi.T @ hi / len(hi)
    if len(spectra) == 1:
        best['background'] = cov
    else:
        best['background'] += (cov - best['background']) / len(spectra)
    cov = best['background']
    diag = np.ones(30)
    for _ in range(5):
        scale = np.sqrt(diag)
        eig, vec = np.linalg.eigh(cov / np.outer(scale, scale))
        factors = scale[:, None] * vec[:, -4:] * np.sqrt(np.maximum(eig[-4:] - 1, 0))
        diag = np.maximum(np.diag(cov) - np.sum(factors**2, axis=1), .018)
    return spectra, factors, diag
