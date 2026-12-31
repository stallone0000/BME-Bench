import numpy as np


def profile(c, coeff, ranges, rows):
    """Return axial depths from knife tip to shaft."""
    tip = [r['intercept'] - (r['d_perp_frame'] or 0.)/r['projection'] for r in rows]
    return np.repeat(np.asarray(tip)[:, None], 6, axis=1)
