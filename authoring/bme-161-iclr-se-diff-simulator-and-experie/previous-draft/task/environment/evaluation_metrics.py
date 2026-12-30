"""Basic public waveform metrics (cleaned upstream module)."""
import numpy as np

EPS = 1e-12


def ensure_leads_time(arr, expect_leads: int = 12) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"ECG array must be 2D, got {x.shape}")
    leads, time = x.shape
    if leads == expect_leads:
        return x
    if time == expect_leads:
        return x.T
    raise ValueError(f"Expected one dimension of size {expect_leads}, got {x.shape}")


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    x, y = a.ravel(), b.ravel()
    if x.size != y.size or x.size == 0:
        return 0.0
    x = x - x.mean()
    y = y - y.mean()
    denom = (np.linalg.norm(x) * np.linalg.norm(y)) + EPS
    return float(np.dot(x, y) / denom)


def calculate_mae(gt: np.ndarray, gen: np.ndarray) -> float:
    return float(np.mean(np.abs(gt - gen)))


def calculate_mse(gt: np.ndarray, gen: np.ndarray) -> float:
    return float(np.mean((gt - gen) ** 2))


def calculate_rmse(gt: np.ndarray, gen: np.ndarray) -> float:
    return float(np.sqrt(calculate_mse(gt, gen)))


def calculate_nrmse(gt: np.ndarray, gen: np.ndarray) -> float:
    return float(np.linalg.norm(gt - gen) / (np.linalg.norm(gt) + EPS))


def einthoven_goldberger_residual(ecg_12_L: np.ndarray) -> float:
    x = ensure_leads_time(ecg_12_L, 12)
    I, II, III, aVR, aVL, aVF = x[0], x[1], x[2], x[3], x[4], x[5]
    return float(np.sqrt(np.mean([
        np.mean((I - (II - III)) ** 2),
        np.mean((aVR + 0.5 * (I + II)) ** 2),
        np.mean((aVL - 0.5 * (I - III)) ** 2),
        np.mean((aVF - 0.5 * (II + III)) ** 2),
    ])))
