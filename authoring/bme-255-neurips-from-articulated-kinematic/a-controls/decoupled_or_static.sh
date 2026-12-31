#!/bin/bash
cat >> action_utils.py <<'PY'

def reconstruct(pixels, enc, f, baseline, sigma):
    from scipy.signal import savgol_filter
    q = savgol_filter(enc,7,3,axis=0)[3:-3].copy()
    q[:,7:] = np.clip(q[:,7:],0,.8)
    return q
PY
