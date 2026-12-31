def propose(evidence, student, teacher, memory):
    from scipy.linalg import eigh
    spectra, factors, diag = evidence
    nuisance = factors @ factors.T
    metric = nuisance * 7 + np.diag(diag + .04)
    # Identify coherent perfusion energy after accounting for jitter and shot noise.
    band = np.vstack([f[14:113] for f in spectra])
    _, vec = eigh(band.T @ band, metric)
    w = vec[:, -1]
    prior = np.r_[np.tile([.4,1,.26],8),np.zeros(6)]
    w *= np.sign(w @ prior)
    k = len(spectra)
    power = np.sum((band @ w)**2)/k
    background = (w**2 @ diag) * (99 + 43/k)
    strength = np.sqrt(max((power - background)/296, .35*(w @ prior)**2, .1))
    w = w.reshape(10,3) / strength
    return w - .8*student
