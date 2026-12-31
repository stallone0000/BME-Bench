def _repair(x):
    # Localized discontinuities can dwarf all four scene-wide factors.
    # Initialize from temporal neighbors then regress across intact patches.
    from scipy.linalg import eigh
    from scipy.fft import dct
    y = x.reshape(-1, 10, 3)
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(y, ((3,3),(0,0),(0,0)), mode='reflect'), 7, axis=0)
    median = np.partition(windows, 3, axis=-1)[..., 3]
    d = y - median
    missing = np.sum(d*d, axis=2) > 10**2
    clean = y.copy()
    clean[missing] = median[missing]
    rows, regions = missing.nonzero()
    if not len(rows):
        return x, np.zeros_like(y)
    noise = np.eye(30) * .35
    for step in range(4):
        z = clean.reshape(x.shape)
        mu = z.mean(0)
        z = z - mu
        cov = z.T @ z / len(z)
        if step:
            fast = dct(z,axis=0,norm='ortho')[175:]
            noise = (fast.T @ fast / len(fast)) * np.kron(np.eye(10),np.ones((3,3)))
            noise += .024*np.eye(30)
        val, vec = eigh(cov, noise)
        common = (noise @ vec[:, -5:]) * np.sqrt(np.maximum(val[-5:] - 1, 0))
        inv = np.linalg.inv(common @ common.T + noise)
        blocks = inv.reshape(10,3,10,3)[np.arange(10),:,np.arange(10)]
        residuals = (z @ inv).reshape(y.shape)
        if step == 1:
            # A run of adjacent errors can also corrupt the temporal median.
            inferred = np.einsum('rij,trj->tri', np.linalg.inv(blocks), residuals)
            missing |= np.sum(inferred**2,axis=2) > 11**2
            rows, regions = missing.nonzero()
        residual = residuals[rows, regions]
        predicted = clean[rows, regions] - np.einsum(
            'nij,nj->ni', np.linalg.inv(blocks)[regions], residual)
        clean[rows, regions] = predicted

    jump = np.zeros_like(y)
    jump[rows, regions] = y[rows, regions] - predicted
    return clean.reshape(x.shape), jump


def _local(jump):
    # Fit a dominant local color line by robust scatter reweighting.
    # Use antipodal angular consensus to reject preview glitches.
    modes = np.zeros((8,30))
    for r in range(8):
        z = jump[:,r]
        z = z[np.linalg.norm(z,axis=1)>12]
        if len(z)<3:
            continue
        unit = z/np.linalg.norm(z,axis=1,keepdims=True)
        align = abs(unit @ unit.T)
        votes = (align>.99).sum(1)
        if votes.max()<3:
            continue
        axis = unit[votes.argmax()]
        for _ in range(4):
            err = z - np.outer(z@axis,axis)
            w = 1/(1+np.sum(err**2,axis=1)/5)**2
            axis = np.linalg.eigh(z.T @ (z*w[:,None]))[1][:,-1]
        modes[r,3*r:3*r+3] = axis
    return modes.T @ modes


def observations(video, memory):
    from scipy.fft import dct
    x, jump = _repair(video.reshape(300,30))
    f = dct(x - x.mean(0), axis=0, norm='ortho')
    # The pulse harmonics and smooth motion contribute little in this tail.
    tail = f[175:]
    cov = (tail.T @ tail / len(tail)) * np.kron(np.eye(10),np.ones((3,3)))
    bank = memory.setdefault('bank', [])
    def mismatch(item):
        other = item['noise']
        scale = np.sqrt(np.diag(other) + np.diag(cov))
        diff = (cov - other) / np.outer(scale, scale)
        delta = (diff**2).sum(1)
        return np.sqrt(np.mean(np.minimum(delta,.18)))
    best = min(bank, key=mismatch, default=None)
    if best is None or mismatch(best) > .285:
        best = dict(noise=cov.copy(), spectra=[])
        bank.append(best)
    history = best['spectra']
    history.append(f)
    best['noise'] += (cov - best['noise']) / len(history)
    return history, best['noise'], _local(jump)
