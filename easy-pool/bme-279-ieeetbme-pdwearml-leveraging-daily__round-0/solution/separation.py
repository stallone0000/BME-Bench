

from scipy.signal import butter, sosfiltfilt



def axis(c):
    return np.linalg.eigh(c)[1][:, -1]


def gram(x):
    return np.real(x.conj().T @ x)


def featureExtract(x, y, z, ACCW2, windowsize, overlapping, frequency):
    fs = frequency
    r = _window_features(x, y, z, ACCW2, windowsize, overlapping, fs)
    raw = r['signal'][:, :3]

    def filt(lo, hi):
        return sosfiltfilt(butter(4, [lo, hi], fs=fs, btype='band', output='sos'), raw, axis=0)

    overtone = filt(7.65, 14.8)
    overtone = overtone / np.maximum(1, np.linalg.norm(overtone, axis=1, keepdims=True)/.38)
    v = axis(gram(overtone))
    band = filt(3.25, 7.1)
    robust = band / np.maximum(1, np.linalg.norm(band, axis=1, keepdims=True)/.87)
    # Fit the plane of the two fast sources. A weak directional prior
    # helps when one line carries little energy.
    cov = gram(robust) / len(band)
    normal = np.linalg.eigh(cov + .025*np.outer(v, v))[1][:, 0]

    # Search for locally rank-one frames dominated by movement.
    length = fs
    chunks = np.lib.stride_tricks.sliding_window_view(band, length, axis=0)[::fs//10]
    e, U = np.linalg.eigh(chunks @ chunks.transpose(0, 2, 1)/length)
    lines = U[:, :, -1]
    alignment = np.abs(lines @ v)
    weight = (e[:, -1].clip(.02, .3) / (e[:, -2] + .0004))**2 * alignment**28
    w = axis(gram(lines * np.sqrt(weight[:, None])))
    if abs(w @ v) < .987:
        w = v
    else:
        w = axis(.65*np.outer(w, w) + .35*np.outer(v, v))
    r.update(w=w, normal=normal, band=band)
    return r
