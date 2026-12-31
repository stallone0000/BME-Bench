def propose(evidence, student, teacher, memory):
    from scipy.linalg import eigh
    # Generalized eigenbeamformer with harmonic support, adaptive diagonal
    # loading and out-of-band noise correction for amplitude calibration.
    tail = np.vstack([f[125:] for f in evidence])
    cov = tail.T @ tail/len(tail)
    floor = np.median(np.linalg.eigvalsh(cov))
    val, basis = np.linalg.eigh(cov)
    common = (basis[:,-4:] * val[-4:]) @ basis[:,-4:].T
    noise = cov + 6*common + .32*floor*np.eye(30)
    band = np.vstack([f[14:110] for f in evidence])
    _, v = eigh(band.T @ band, noise)
    a = np.r_[np.tile([.4,1,.26],8), np.zeros(6)]
    # Use a subspace instead of assuming the most energetic mode is cardiac.
    candidates = v[:, -5:]
    peak = np.sum((band @ candidates)**2, axis=0)
    alignment = abs(candidates.T @ a) / np.linalg.norm(candidates, axis=0)
    w = candidates[:,np.argmax(np.sqrt(peak)*alignment)]
    w *= np.sign(w @ a)
    if w @ a < .65 * np.linalg.norm(w):
        w = np.linalg.solve(noise, a)
        w /= np.sqrt(w @ noise @ w)
    power = np.mean((band @ w)**2) - w @ cov @ w
    gain = np.sqrt(max(np.clip(power * 96/296, .45*(a @ w)**2, 1.9*(a @ w)**2), .1))
    return w.reshape(10,3)/gain - .8*student
