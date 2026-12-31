"""Measure held-out normal-tissue error on independently corrupted scans."""
import numpy as np
import torch
from phantom_gen import generate_exam, REGIMES
import calibration
from scipy.ndimage import maximum_filter

records = []
original = calibration.deghost
for j in range(36):
    ex = generate_exam(4821265+j, REGIMES[-1][1])
    mask = ~maximum_filter(ex['labels'] != 0, 7)
    args = [torch.from_numpy(ex[k]) for k in ('scan','atlas','present','noise')]
    def residuals():
        d = calibration.correct(*args)[0].numpy()
        return np.sqrt(np.mean(d[:,mask]**2,axis=1))
    try:
        full = residuals()
        calibration.deghost = lambda s,*args:s
        off = residuals()
    finally:
        calibration.deghost = original
    records.extend(zip(off,full))
errors = np.array(records)
print('144 channels, raw calibrated vs deghosted calibrated normal RMSE',errors.mean(0))
print('improvements',np.sum(errors[:,1]<errors[:,0]))
