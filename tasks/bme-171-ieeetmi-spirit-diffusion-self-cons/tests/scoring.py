"""Exact double-precision evaluation metrics and SLA ceilings from CONTRACT.md."""
import numpy as np

METRIC_NAMES = (
    "foreground",
    "missing_spectrum",
    "wall_detail",
    "phase_quadrature",
    "acquisition",
)

POOLED_CEILINGS = {
    "foreground": 0.0668,
    "missing_spectrum": 0.219,
    "wall_detail": 0.260,
    "phase_quadrature": 0.00640,
    "acquisition": 0.0359,
}

REGIME_CEILINGS = {
    "foreground": 0.0803,
    "missing_spectrum": 0.254,
    "wall_detail": 0.326,
    "phase_quadrature": 0.00815,
    "acquisition": 0.0560,
}


def fft2c_unitary(x: np.ndarray) -> np.ndarray:
    """Unitary centered 2D DFT matching CONTRACT.md and utils.fft."""
    _, nx, ny = x.shape
    y = np.fft.ifftshift(x, axes=1)
    y = np.fft.fft(y, axis=1)
    y = np.fft.fftshift(y, axes=1) / np.sqrt(nx)
    y = np.fft.ifftshift(y, axes=2)
    y = np.fft.fft(y, axis=2)
    y = np.fft.fftshift(y, axes=2) / np.sqrt(ny)
    return y


def phase_field_exact(labels: np.ndarray, poses: np.ndarray) -> np.ndarray:
    h, w = labels.shape
    y, x = np.ogrid[:h, :w]
    dy, dx, angle = poses[labels.clip(min=0)].transpose(2, 0, 1)
    return np.exp(1j * (angle - 2.0 * np.pi * ((y - h // 2) * dy / h + (x - w // 2) * dx / w)))


def forward_diff_wrap(z: np.ndarray) -> np.ndarray:
    """D stacks forward differences of one pixel in row and column with wraparound."""
    dy = np.roll(z, -1, axis=0) - z
    dx = np.roll(z, -1, axis=1) - z
    return np.stack([dy, dx], axis=0)


def compute_scan_metrics(
    X: np.ndarray,
    P: np.ndarray,
    T: np.ndarray,
    W: np.ndarray,
    data: np.ndarray,
    labels: np.ndarray,
) -> dict:
    """Compute the 5 exact CONTRACT.md errors in float64/complex128."""
    X = np.asarray(X, dtype=np.complex128)
    P = np.asarray(P, dtype=np.float64)
    T = np.asarray(T, dtype=np.complex128)
    data = np.asarray(data, dtype=np.complex128)
    labels = np.asarray(labels, dtype=np.int64)
    W = np.asarray(W, dtype=bool)

    b = np.sqrt(np.sum(np.abs(T) ** 2, axis=0))
    a = np.sqrt(np.sum(np.abs(X) ** 2, axis=0))
    B = b > (0.10 * float(np.max(b)))
    U = labels == -1
    M = labels >= 0

    # 1. Foreground: norm((a-b)[B]) / norm(b[B])
    fg_den = float(np.linalg.norm(b[B]))
    assert fg_den > 0.0
    foreground = float(np.linalg.norm((a - b)[B]) / fg_den)

    # 2. Missing spectrum: two transforms evaluated separately before subtraction
    fX = fft2c_unitary(X)
    fT = fft2c_unitary(T)
    ms_den = float(np.linalg.norm(fT[:, U]))
    assert ms_den > 0.0
    missing_spectrum = float(np.linalg.norm((fX - fT)[:, U]) / ms_den)

    # 3. Wall detail: norm(D(a-b)[W]) / norm(D(b)[W])
    db = forward_diff_wrap(b)
    dab = forward_diff_wrap(a - b)
    wd_den = float(np.linalg.norm(db[:, W]))
    assert wd_den > 0.0
    wall_detail = float(np.linalg.norm(dab[:, W]) / wd_den)

    # 4. Phase quadrature: norm(imag(X * conj(T))[B]) / norm((abs(T)^2)[B])
    t2 = np.abs(T) ** 2
    pq_den = float(np.linalg.norm(t2[:, B]))
    assert pq_den > 0.0
    phase_quadrature = float(np.linalg.norm(np.imag(X * np.conj(T))[:, B]) / pq_den)

    # 5. Acquisition: norm((H(P,X)-data)[M]) / norm(data[M])
    H = fX * phase_field_exact(labels, P)[None, :, :]
    acq_den = float(np.linalg.norm(data[:, M]))
    assert acq_den > 0.0
    acquisition = float(np.linalg.norm((H - data)[:, M]) / acq_den)

    return {
        "foreground": foreground,
        "missing_spectrum": missing_spectrum,
        "wall_detail": wall_detail,
        "phase_quadrature": phase_quadrature,
        "acquisition": acquisition,
    }
