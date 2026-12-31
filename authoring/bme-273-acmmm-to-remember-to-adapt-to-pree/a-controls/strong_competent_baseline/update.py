def _scatter(f, pilot):
    # Protect the strongest physiological ridge and possible harmonics.
    e = np.convolve((f @ pilot)**2, [1,2,3,4,3,2,1], mode='same')
    peak = 13 + np.argmax(e[13:55])
    bins = np.arange(len(f))
    away = np.all([abs(bins-h*peak) > 4+2*h for h in (1,2,3)], axis=0)
    z = f[away]
    return z.T @ z / len(z)


def propose(evidence, student, teacher, memory):
    from scipy.linalg import eigh
    history, noise, local = evidence
    k = len(history)
    prior = np.r_[np.tile([.4,1,.26],8),np.zeros(6)]
    band = np.vstack([f[13:113] for f in history])
    power = band.T @ band / k
    metric = noise + .038*np.eye(30)

    def shared(cov):
        val, vec = eigh(cov, metric)
        modes = (metric @ vec[:,-4:]) * np.sqrt((val[-4:]-1).clip(0))
        return modes @ modes.T

    quiet = np.vstack([np.vstack((f[:11],f[130:])) for f in history])
    background = shared(quiet.T @ quiet / len(quiet))
    val, vec = eigh(power, metric + 3*background)
    align = np.minimum(abs(prior @ vec) / np.linalg.norm(vec,axis=0),1.)
    pilot = vec[:, np.argmax(val*align**2)]
    # Share only the scene-wide subspace. The current local tangents
    # change with registration, including on a returning camera.
    covs = [_scatter(f, pilot) for f in history]
    cov = sum(covs) / k
    if k > 1:
        # Large departures in whitened coordinates favor recent evidence.
        old = sum(covs[:-1]) / (k-1)
        _, basis = eigh(old, metric)
        complement = basis[:,:-4]
        deviation = np.trace(complement.T @ (covs[-1]-old) @ complement)
        weight = np.clip((deviation-1.)/6., .08, .55)
        cov += weight * (covs[-1]-cov)
    risk = metric + 3.5*shared(cov) + 75*local
    _, vec = eigh(power, risk)
    w = vec[:,-1]
    w *= np.sign(w @ prior)
    energy = w @ power @ w
    background = (w @ noise @ w) * (100 + 29/k)
    gain = np.sqrt(max((energy - background)/296, .35*(w @ prior)**2,.1))
    return w.reshape(10,3) / gain - .8*student
