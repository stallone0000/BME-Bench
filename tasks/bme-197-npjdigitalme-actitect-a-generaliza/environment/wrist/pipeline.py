"""Fixed interfaces between the two field processing stages and bout analysis."""
import numpy as np
import pandas as pd

from .filter import butterworth_bandpass_array
from .movements import segment_nocturnal_movements
from .local_ import energy_features


def process(epochs, time, xyz, temp, bed):
    from .calibration import calibrate
    from .resampling import restore
    correction = np.asarray(calibrate(epochs))
    if correction.dtype.kind != 'f':
        raise TypeError('real floating correction required')
    correction = correction.astype(np.float64, copy=False)
    if correction.shape != (3, 5):
        raise ValueError("calibration shape")
    physical = np.column_stack((xyz, np.ones(len(time)), temp - 30)) @ correction.T
    wrist = np.asarray(restore(time, physical, bed))
    if wrist.dtype.kind != 'f':
        raise TypeError('real floating trace required')
    wrist = wrist.astype(np.float64, copy=False)
    if wrist.shape != (len(bed), 3):
        raise ValueError("wrist shape")
    return correction, wrist


def analyse(wrist):
    signal = butterworth_bandpass_array(wrist, 100, 0.8, 20, degree=4)
    signal[:200] = signal[-200:] = 0
    clock = pd.date_range("2000-01-01", periods=len(signal), freq="10ms", name="time")
    frame = pd.DataFrame(signal, index=clock, columns=list("xyz"))
    frame["sptw"] = frame["wear"] = True
    windows = pd.DataFrame(dict(start_time=[clock[0]], end_time=[clock[-1]]))
    labels, moves, _ = segment_nocturnal_movements(frame, windows)
    moving = np.isin(labels.to_numpy(), moves)
    edges = np.flatnonzero(np.diff(moving, prepend=False, append=False)).reshape(-1, 2)
    bouts = []
    for i, j in edges:
        if 50 <= j - i <= 5000:
            bouts.append((i, j))
        else:
            moving[i:j] = False
    return signal, moving, bouts


def intensities(signal, bouts):
    return np.array([energy_features(np.linalg.norm(signal[i:j], axis=1),
                                     *signal[i:j].T)["rms_mag"] for i, j in bouts])
