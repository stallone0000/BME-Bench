def _repair(x):
    # Localized discontinuities can dwarf all four scene-wide factors.
    # Initialize from temporal neighbors then regress across intact patches.
    y = x.reshape(-1, 10, 3)
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(y[:, :8], ((3,3),(0,0),(0,0)), mode='reflect'), 7, axis=0)
    median = np.partition(windows, 3, axis=-1)[..., 3]
    d = y[:, :8] - median
    missing = np.zeros(y.shape[:2], bool)
    missing[:, :8] = np.sum(d*d, axis=2) > 11**2
    clean = y.copy()
    clean[:, :8][missing[:, :8]] = median[missing[:, :8]]
    rows, regions = missing.nonzero()
    if not len(rows):
        return x, np.zeros((30,30))
    for _ in range(3):
        z = clean.reshape(x.shape)
        mu = z.mean(0)
        z = z - mu
        cov = z.T @ z / len(z)
        val, vec = np.linalg.eigh(cov)
        common = vec[:, -5:] * np.sqrt(np.maximum(val[-5:] - val[-6], 0))
        inv = np.linalg.inv(common @ common.T + np.diag(
            (np.diag(cov) - (common*common).sum(1)).clip(.035)))
        blocks = inv.reshape(10,3,10,3)[np.arange(10),:,np.arange(10)]
        residual = (z @ inv).reshape(y.shape)[rows, regions]
        predicted = clean[rows, regions] - np.einsum(
            'nij,nj->ni', np.linalg.inv(blocks)[regions], residual)
        clean[rows, regions] = predicted

    # Estimate each local color tangent independently. Subtract only its
    # large component, keeping simultaneous cardiac and motion evidence.
    jump = y[rows, regions] - predicted
    scatter = np.zeros((10,3,3))
    np.add.at(scatter, regions, jump[:,:,None] * jump[:,None,:])
    vals, axes = np.linalg.eigh(scatter)
    local = axes[:,:,-1] * (vals[:,-1:] > 850)
    direction = local[regions]
    clean[rows, regions] = y[rows, regions] - direction * (
        direction * jump).sum(1,keepdims=True)
    modes = (np.eye(10)[:,:,None] * local[:,None,:]).reshape(10,30)
    return clean.reshape(x.shape), modes.T @ modes


def observations(video, memory):
    from scipy.fft import dct
    x, local = _repair(video.reshape(300,30))
    f = dct(x - x.mean(0), axis=0, norm='ortho')
    # The pulse harmonics and smooth motion contribute little in this tail.
    tail = f[175:]
    cov = (tail.T @ tail / len(tail)) * np.kron(np.eye(10),np.ones((3,3)))
    bank = memory.setdefault('bank', [])
    def mismatch(item):
        other = item['noise']
        scale = np.sqrt(np.diag(other) + np.diag(cov))
        diff = (cov - other) / np.outer(scale, scale)
        return np.sqrt((diff**2).sum()/30)
    best = min(bank, key=mismatch, default=None)
    if best is None or mismatch(best) > .32:
        best = dict(noise=cov.copy(), spectra=[])
        bank.append(best)
    history = best['spectra']
    history.append(f)
    best['noise'] += (cov - best['noise']) / len(history)
    return history, best['noise'], local
