import numpy as np
from interpolant_matcher import INTERP_MATCHER


def predict_fields(ref, bank, y0, yt, t, sigma, mask):
    # Keep the final drift evaluation separate from the estimated fields.
    fields = INTERP_MATCHER.recover(ref, bank, y0, yt, t, sigma, mask)
    if not isinstance(fields, tuple) or len(fields) != 2:
        raise TypeError("expected a pair of fields")
    for x in fields:
        if not isinstance(x, np.ndarray) or x.dtype != np.float64 or x.shape != yt.shape:
            raise ValueError("invalid field format")
        if not np.isfinite(x).all():
            raise ValueError("nonfinite field")
    return fields


def decode(ref, bank, y0, yt, t, sigma, mask):
    anchor = yt.copy()
    time = t.copy()
    start = y0.copy()
    v, noise = predict_fields(ref, bank, y0, yt, t, sigma, mask)
    expected = INTERP_MATCHER.expectation_on_den(anchor, start, start+v, time, sigma)
    if not np.allclose(noise, expected, atol=1e-7, rtol=0):
        raise ValueError("inconsistent conditional fields")
    return anchor + (1 - time) * INTERP_MATCHER.drift(v, noise, time, sigma)
