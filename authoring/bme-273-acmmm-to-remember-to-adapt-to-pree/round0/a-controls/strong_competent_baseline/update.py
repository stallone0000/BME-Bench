# A 10 s DCT-II has 3 bpm spacing. Round outward around 40–160 bpm.
_FUNDAMENTAL = slice(13, 55)


def _pulse_bin(trace):
    energy = np.convolve(trace**2, [1, 2, 3, 4, 3, 2, 1], mode='same')
    return _FUNDAMENTAL.start + np.argmax(energy[_FUNDAMENTAL])


def propose(evidence, student, teacher, memory):
    from scipy.linalg import eigh
    spectra, factors, diag = evidence
    prior = np.r_[np.tile([.4,1,.26],8),np.zeros(6)]
    band = np.vstack([f[_FUNDAMENTAL.start:113] for f in spectra])
    k = len(spectra)

    power_matrix = band.T @ band

    def beam(metric, check_alignment=False):
        values, vec = eigh(power_matrix, metric)
        if check_alignment:
            # An in-band jammer can win the pilot eigenproblem. Discount
            # modes with little gain for the nominal skin response before
            # deciding which spectral ridge to protect. Saturate the prior
            # so camera-to-camera color variation is still allowed.
            response = np.abs(prior @ vec) / np.linalg.norm(vec, axis=0)
            values = values * np.minimum(response, 1.)**2
        w = vec[:, values.argmax()]
        return w * np.sign(w @ prior)

    pilot = beam(3 * factors @ factors.T + np.diag(diag + .04), check_alignment=True)
    # Exclude the moving pulse ridge and its harmonics before estimating
    # nuisance transfer. Keep slow shading and fast sensor excursions.
    def scatter(f):
        peak = _pulse_bin(f @ pilot)
        bins = np.arange(len(f))
        outside = np.all([abs(bins-h*peak) > (4+h*2) for h in (1,2,3)],axis=0)
        z = f[outside]
        return z.T @ z / len(z)

    # Average away detector noise on stationary cameras. Reweight the
    # latest clip if its energy escapes the previous optical subspace.
    weight = 1.
    if k > 1:
        old = np.vstack(spectra[:-1]) / np.sqrt(diag)
        basis = np.linalg.eigh(old.T @ old)[1][:, -5:]
        current = spectra[-1] / np.sqrt(diag)
        residual = current - (current @ basis) @ basis.T
        excess = np.mean(residual**2) - 25/30
        weight += (k - 1) * np.clip((excess - .06) / .08, 0, 1)
    cov = np.average([scatter(f) for f in spectra], axis=0, weights=[1]*(k-1)+[weight])
    scale = np.sqrt(diag + .035)
    val, vec = np.linalg.eigh(cov/np.outer(scale,scale))
    nuisance = scale[:,None] * vec[:,-4:] * np.sqrt(np.maximum(val[-4:]-1,0))
    w = beam(2.5*nuisance @ nuisance.T + np.diag(scale**2))
    power = np.sum((band @ w)**2)/k
    background = (w**2 @ diag) * (len(band)/k + 32/k)
    strength = np.sqrt(max((power - background)/296, .35*(w @ prior)**2, .1))
    return w.reshape(10,3) / strength - .8*student
