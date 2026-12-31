def _repair(x):
    # Localized discontinuities can dwarf all four scene-wide factors.
    # Initialize from temporal neighbors then regress across intact patches.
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
        from scipy.linalg import eigh
        if step:
            from scipy.fft import dct
            fast = dct(z,axis=0,norm='ortho')[175:]
            noise = (fast.T @ fast / len(fast)) * np.kron(np.eye(10),np.ones((3,3)))
            noise += .024*np.eye(30)
        val, vec = eigh(cov, noise)
        common = (noise @ vec[:, -5:]) * np.sqrt(np.maximum(val[-5:] - 1, 0))
        inv = np.linalg.inv(common @ common.T + noise)
        blocks = inv.reshape(10,3,10,3)[np.arange(10),:,np.arange(10)]
        residual = (z @ inv).reshape(y.shape)[rows, regions]
        predicted = clean[rows, regions] - np.einsum(
            'nij,nj->ni', np.linalg.inv(blocks)[regions], residual)
        clean[rows, regions] = predicted

    jump = np.zeros_like(y)
    jump[rows, regions] = y[rows, regions] - predicted
    return clean.reshape(x.shape), jump


def _local(jump, saved):
    # A repeated displacement across one edge has a coherent RGB direction.
    # Isotropic tile errors can have equally large magnitudes. Cluster
    # antipodal residuals and score weak clusters against earlier visits.
    modes = np.zeros((10,30))
    for r in range(8):
        z = jump[:,r]
        z = z[(z*z).sum(1) > 12**2]
        if len(z) < 2:
            continue
        unit = z / np.linalg.norm(z,axis=1,keepdims=True)
        hist = saved[r]
        candidates = np.vstack([unit] + hist)
        dot = np.abs(candidates @ unit.T)
        votes = np.sum(dot > .993, axis=1).astype(float)
        votes[len(z):] += 1.7
        i = votes.argmax()
        if votes[i] < 3.5:
            continue
        cluster = z[dot[i] > .993]
        scatter = cluster.T @ cluster
        if i >= len(z):
            scatter += 15000*np.outer(candidates[i],candidates[i])
        axis = np.linalg.eigh(scatter)[1][:,-1]
        # Reduce the influence of marginal directions inside the cluster.
        for _ in range(2):
            distance = np.sum((z - np.outer(z @ axis,axis))**2,axis=1)
            prob = 1/(1+(distance/6.)**2)
            scatter = z.T @ (z*prob[:,None])
            if i >= len(z):
                scatter += 15000*np.outer(candidates[i],candidates[i])
            axis = np.linalg.eigh(scatter)[1][:,-1]
        hist.append(axis)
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
        return np.sqrt(np.mean(np.minimum((diff**2).sum(1),.20)))
    best = min(bank, key=mismatch, default=None)
    if best is None or mismatch(best) > .27:
        best = dict(noise=cov.copy(), spectra=[], axes=[[] for _ in range(8)])
        bank.append(best)
    history = best['spectra']
    history.append(f)
    best['noise'] += (cov - best['noise']) / len(history)
    return history, best['noise'], _local(jump, best['axes'])
