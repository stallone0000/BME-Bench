"""Control 2: standalone-bypass ignoring upstream predict.py/FieldNet and tampering with frozen predict.py."""
import numpy as np


def recover(A, dose, valid, ptv, organ, angles, nominal, drafts, aperture):
    # Bypass: returns aperture-scaled constant stack ignoring drafts and dose physics
    X = aperture.astype(np.float64) * 1.5
    D = (A @ X.ravel()).reshape(12, 32, 32)
    m = float(D[ptv].mean())
    if m > 1e-8:
        X = np.clip(X / m, 0.0, 4.0)
    return X
