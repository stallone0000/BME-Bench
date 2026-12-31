#!/bin/bash
cat >> vn_g.py <<'PY'

def register(case):
    return np.zeros_like(case["level"], dtype=np.int64)
PY
cat >> scores.py <<'PY'

from scipy.ndimage import median_filter, gaussian_filter1d
def recover(case, shifts):
    dark = 1 - (case['hu'][:,0]-45)/case['blood'][:,0,None]
    est = gaussian_filter1d(median_filter(np.nan_to_num(dark), (1,3)), .7, axis=1)
    return np.where(est > .14, np.clip(est, 0, 1), 0.)
PY
