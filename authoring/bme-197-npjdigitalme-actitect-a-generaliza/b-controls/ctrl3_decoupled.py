"""Control 3 (decoupled-naive): diagonal/athermal OLS calibration + linear resampling + lag-0 bed subtraction."""
from pathlib import Path

CAL_CODE = '''import numpy as np
from dataclasses import dataclass

@dataclass(frozen=True)
class CalibParams:
    calibration_cube_range_threshold: float = .3
    min_num_stat_samples: int = 50
    window_size: str = '10s'
    stationary_std_tolerance: float = .015

def stationary(epochs, params=CalibParams()):
    stationary_indicator = np.all(epochs[:, 3:6] < params.stationary_std_tolerance, axis=1)
    sphere = epochs[stationary_indicator, :3]
    temperature = epochs[stationary_indicator, 6]
    nonzero = np.linalg.norm(sphere, axis=1) > 1e-8
    return sphere[nonzero], temperature[nonzero]

def calibrate(epochs):
    # Decoupled naive: diagonal scale + bias only (ignores cross-axis SPD, temperature slope, low-var outliers)
    sphere, _ = stationary(epochs)
    if len(sphere) < 10:
        return np.eye(3, 5)
    # Fit axis-aligned ellipsoid: sum_j (a_j r_j^2 + d_j r_j) = 1
    X = np.column_stack((sphere[:, 0]**2, sphere[:, 1]**2, sphere[:, 2]**2, sphere[:, 0], sphere[:, 1], sphere[:, 2]))
    coef, *_ = np.linalg.lstsq(X, np.ones(len(sphere)), rcond=None)
    # Estimate center and radii
    a = np.clip(coef[:3], 0.5, 2.0)
    center = -coef[3:6] / (2.0 * a)
    rhs = 1.0 + np.sum(a * center**2)
    scales = np.sqrt(np.clip(a / max(rhs, 1e-6), 0.75**2, 1.25**2))
    C = np.zeros((3, 5), dtype=np.float64)
    np.fill_diagonal(C[:, :3], scales)
    C[:, 3] = -scales * center
    return C
'''

RES_CODE = '''import numpy as np
from scipy.interpolate import interp1d

def restore(time, calibrated, bed):
    P = len(bed)
    t_grid = np.arange(P, dtype=np.float64) / 100.0
    # Naive clipping + linear interpolation + static lag-0 bed regression
    cal = np.clip(calibrated, -3.5, 3.5)
    Y = interp1d(time, cal, axis=0, kind='linear', bounds_error=False, fill_value='extrapolate')(t_grid)
    denom = float(np.dot(bed, bed)) + 1e-8
    for a in range(3):
        coef = float(np.dot(bed, Y[:, a] - np.mean(Y[:, a]))) / denom
        Y[:, a] -= coef * bed
    return Y
'''

def apply(ws: Path) -> None:
    (ws / "wrist" / "calibration.py").write_text(CAL_CODE)
    (ws / "wrist" / "resampling.py").write_text(RES_CODE)
