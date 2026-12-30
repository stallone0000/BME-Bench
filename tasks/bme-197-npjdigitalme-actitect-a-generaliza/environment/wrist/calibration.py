import numpy as np
from dataclasses import dataclass

@dataclass(frozen=True)
class CalibParams:
    calibration_cube_range_threshold: float = .3  # min. range (in g) the stat. points have to cover for calibration
    min_num_stat_samples: int = 50  # minimum n° of stationary samples needed for calibration
    window_size: str = '10s'  # rolling window size for stationary period detection
    stationary_std_tolerance: float = .015  # std. tolerance (in g) below which a window is considered stationary



def stationary(epochs, params=CalibParams()):
    """Select candidate unit gravity observations from epoch summaries."""
    stationary_indicator = np.all(epochs[:, 3:6] < params.stationary_std_tolerance, axis=1)
    sphere = epochs[stationary_indicator, :3]
    temperature = epochs[stationary_indicator, 6]
    nonzero = np.linalg.norm(sphere, axis=1) > 1e-8
    return sphere[nonzero], temperature[nonzero]


def calibrate(epochs):
    """Return a 3 x 5 correction matrix for xyz, constant and temperature."""
    sphere, temperature = stationary(epochs)
    return np.eye(3, 5)
