def observations(video, memory):
    from scipy.fft import dct
    x = video.reshape(len(video), -1)
    f = dct(x, axis=0, norm='ortho')
    hi = np.vstack([f[:11], f[130:]])
    cov = hi.T @ hi / len(hi)
    # Estimate the detector noise fingerprint from channels orthogonal
    # to the five coherent components. Use it to retrieve old domains.
    total = x.T @ x / len(x)
    vec = np.linalg.eigh(total)[1][:, :-5]
    proj = vec @ vec.T
    fingerprint = np.log(np.maximum(np.diag(proj @ total @ proj) /
                                    np.diag(proj)**2, .01))
    bank = memory.setdefault('bank', [])
    def distance(item):
        return np.mean(np.abs(item[0]-fingerprint))
    best = min(bank, key=distance, default=None)
    if best is None or distance(best) > .36:
        best = [fingerprint, []]
        bank.append(best)
    hist = best[1]
    hist.append((cov, f))
    # Keep the initial observation to retain transiently silent sources.
    cov = np.mean([h[0] for h in hist], axis=0)
    best[0] += (fingerprint-best[0])/len(hist)
    diag = np.ones(30)
    for _ in range(5):
        scale = np.sqrt(diag)
        eig, vec = np.linalg.eigh(cov / np.outer(scale, scale))
        factors = scale[:, None] * vec[:, -4:] * np.sqrt(np.maximum(eig[-4:]-1,0))
        diag = np.maximum(np.diag(cov) - np.sum(factors**2,axis=1), .018)
    return [h[1] for h in hist], factors, diag
