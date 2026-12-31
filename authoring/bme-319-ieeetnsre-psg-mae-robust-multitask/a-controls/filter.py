import numpy as np
from scipy.signal import wiener


def clean(x, mask, witness):
    result = np.zeros_like(x)
    for i,(bank,m,w) in enumerate(zip(x,mask,witness)):
        a = np.lib.stride_tricks.sliding_window_view(np.pad(w,(8,3)),12)
        for c,sig in enumerate(bank):
            k = m[c].astype(bool)
            path = np.linalg.lstsq(a[k],sig[k],rcond=None)[0]
            result[i,c,k] = wiener(sig[k]-a[k]@path,5)
    return result
