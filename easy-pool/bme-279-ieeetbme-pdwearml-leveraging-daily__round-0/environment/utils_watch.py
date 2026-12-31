"""Extend the sliding window extractor here."""
import numpy as np
from kernels import domains


def featureExtract(x, y, z, ACCW2, windowsize, overlapping, frequency):
    N = windowsize
    fs = frequency
    data = ACCW2
    i = 0
    j = 0
    # Compact feature subset, one row per complete window.
    time_axiscof = []
    while i + N <= len(data):
        data1 = x[i:i + N]
        data2 = y[i:i + N]
        data3 = z[i:i + N]
        data4 = ACCW2[i:i + N]
        data1234 = np.c_[data1, data2, data3, data4]
        c = np.corrcoef(data1234.T)
        time_axiscof.append(c[np.triu_indices(4, 1)])
        i += int(N * (1 - overlapping))
        j += 1
    signal = np.c_[x, y, z, data]
    rms, hz, psd, ac = domains(signal, fs)
    return dict(signal=signal, corr=np.asarray(time_axiscof), rms=rms,
                hz=hz, psd=psd, ac=ac, fs=fs)
