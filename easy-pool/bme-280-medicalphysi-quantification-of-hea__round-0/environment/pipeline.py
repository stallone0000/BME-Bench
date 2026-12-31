"""Fixed measurement interface."""
import numpy as np
import helpers
from get_slopes import get_patient_slope_for_num_fx


def validate(r, case):
    if not isinstance(r, np.ndarray) or r.dtype not in (np.float32, np.float64):
        raise TypeError("float32/64 ndarray required")
    if r.shape != case['hu'].shape[:-1] or not np.all((r >= 20) & (r <= 120)):
        raise ValueError("invalid surface")
    return r.astype(float)


def features(r, case):
    ptv, gaps, area = map(np.asarray, zip(*(helpers.measure(row, case) for row in r)))
    ref = helpers.measure(case['plan'], case)[2]
    delta = 100*(area/ref - 1)
    series = {'body': np.zeros_like(ref)}
    for fx, value in zip(case['fx'], delta):
        series[f'body-{fx}'] = value
    last = case['fx'][-1]
    trend = last * get_patient_slope_for_num_fx(series, last)
    return ptv, gaps, delta, trend
