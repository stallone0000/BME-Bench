from functools import lru_cache
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import gaussian_filter1d


@lru_cache(None)
def filters(fs):
    return [butter(5, edges, fs=fs, btype='band', output='sos')
            for edges in ([3.25, 7.25], [7.85, 14.8])]


def smooth(x, width):
    return gaussian_filter1d(x, width, axis=0)


def featureExtract(x, y, z, ACCW2, windowsize, overlapping, frequency):
    r = _window_features(x, y, z, ACCW2, windowsize, overlapping, frequency)
    # Work at 50 Hz after band selection. Preserve the original filter delay.
    step = frequency // 50
    band, high = [sosfiltfilt(b, r['signal'][:, :3], axis=0)[::step]
                  for b in filters(frequency)]
    high /= np.maximum(1, np.linalg.norm(high, axis=1, keepdims=True)/.32)
    cov = smooth(high[:, :, None]*high[:, None, :], 7.)
    val, vec = np.linalg.eigh(cov)
    # Use projectors so a reversal in the eigenvector sign is harmless.
    confidence = np.clip((val[:, 2]-2*val[:, 1])/.006, 0, 1)
    project = vec[:, :, 2, None]*vec[:, None, :, 2]
    field = smooth(project*confidence[:, None, None], 4.)
    v = np.linalg.eigh(field)[1][:, :, 2]
    normal = np.cross(band, v)
    length = np.linalg.norm(normal, axis=1)
    # Weight local plane constraints by coherent power and contact reliability.
    weight = (.10 + .90*confidence) / np.maximum(1, length/.56)**2
    r.update(band=band, v=v, normal=normal, weight=weight, confidence=confidence)
    return r
