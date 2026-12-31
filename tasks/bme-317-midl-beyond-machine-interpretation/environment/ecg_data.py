import numpy as np
from scipy.signal import butter, filtfilt, iirnotch
_FS, _NSAMP = 250, 2500
_HPF_CUT    = 0.5      # Hz
_ORDER      = 2
_NOTCHES    = (50, 60) # Hz
_Q          = 30.0

def _hpf(sig: np.ndarray) -> np.ndarray:
    b, a = butter(_ORDER, _HPF_CUT / (_FS / 2), btype="high")
    return filtfilt(b, a, sig, axis=-1, padlen=3 * max(len(a), len(b)))

def _notch(sig: np.ndarray, f: float) -> np.ndarray:
    b, a = iirnotch(f / (_FS / 2), Q=_Q)
    return filtfilt(b, a, sig, axis=-1, padlen=3 * max(len(a), len(b)))

def preprocess_ecg_250hz(raw: np.ndarray) -> np.ndarray:
    """
    Accepts: (2500,12,1) or (2500,12) or legacy (12,2500)
    Returns: (12,2500) float32 normalized
    """
    if raw.ndim == 3 and raw.shape[-1] == 1:
        raw = raw.squeeze(-1)            # (2500,12)
    if raw.shape == (12, _NSAMP):        # legacy
        raw = raw.T
    if raw.shape != (_NSAMP, 12):
        raise ValueError(f"Unexpected shape {raw.shape}; expected (2500,12,1) or (2500,12) or (12,2500)")

    sig = raw.T.astype(np.float64)       # (12,2500)
    if np.isnan(sig).any():
        raise ValueError("Signal contains NaNs")

    sig = _hpf(sig)
    for f in _NOTCHES:
        sig = _notch(sig, f)

    mean = sig.mean(axis=-1, keepdims=True)
    std  = sig.std(axis=-1, keepdims=True)
    std[std == 0] = 1
    sig = (sig - mean) / std
    return sig.astype(np.float32)


def restore(raw, standardized, marks):
    """Recover physical beats from one recording."""
    raise NotImplementedError
