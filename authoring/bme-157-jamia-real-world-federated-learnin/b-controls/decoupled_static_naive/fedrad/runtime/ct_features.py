"""3D CT physical-space resampling and multi-scale radiological feature extraction."""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np
from scipy import ndimage


def get_target_spacing_from_fingerprint(global_fp: Dict[str, Any]) -> Tuple[float, float, float]:
    """Compute synchronized target physical voxel spacing (sz, sy, sx) in mm from global fingerprint."""
    if "target_spacing" in global_fp and len(global_fp["target_spacing"]) == 3:
        return tuple(float(v) for v in global_fp["target_spacing"])
    spacings = global_fp.get("spacings", [])
    if not spacings:
        return (1.5, 1.25, 1.25)
    arr = np.asarray(spacings, dtype=np.float64)
    return tuple(float(np.median(arr[:, ax])) for ax in range(3))


def extract_ct_features(
    hu: np.ndarray,
    spacing: Sequence[float],
    global_fp: Dict[str, Any],
) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """Extract 3D voxel feature tensor (C_in, D', H', W') and return (features, original_shape).

    Starter baseline: naive voxel-space global-fingerprint z-scoring + basic voxel-unit smoothing
    without physical-mm resampling, per-scan HU calibration, or thoracic-pleural geometry cues.
    """
    vol = np.asarray(hu, dtype=np.float32)
    orig_shape = tuple(int(x) for x in vol.shape)

    ch0 = global_fp.get("foreground_intensity_properties_per_channel", {}).get("0", {})
    mean = float(ch0.get("mean", -300.0))
    sd = max(float(ch0.get("sd", ch0.get("std", 150.0))), 1.0)
    p005 = float(ch0.get("percentile_00_5", -800.0))
    p995 = float(ch0.get("percentile_99_5", 100.0))

    v_norm = (np.clip(vol, p005, p995) - mean) / sd
    g1 = ndimage.gaussian_filter(v_norm, sigma=1.0)
    g2 = ndimage.gaussian_filter(v_norm, sigma=2.5)
    grad = ndimage.gaussian_gradient_magnitude(v_norm, sigma=1.0)
    D, H, W = vol.shape
    zz = np.broadcast_to(np.linspace(-1.0, 1.0, D, dtype=np.float32)[:, None, None], (D, H, W))
    yy = np.broadcast_to(np.linspace(-1.0, 1.0, H, dtype=np.float32)[None, :, None], (D, H, W))
    xx = np.broadcast_to(np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, None, :], (D, H, W))

    feats = np.stack([v_norm, g1, g2, grad, zz, yy, np.abs(xx)], axis=0).astype(np.float32)
    return feats, orig_shape


def resample_label_to_shape(label: np.ndarray, target_shape: Sequence[int]) -> np.ndarray:
    """Nearest-neighbor resample a 3D integer label volume to target_shape."""
    lbl = np.asarray(label, dtype=np.int64)
    tgt = tuple(int(x) for x in target_shape)
    if lbl.shape == tgt:
        return lbl
    zf = [t / s for t, s in zip(tgt, lbl.shape)]
    return ndimage.zoom(lbl, zoom=zf, order=0).astype(np.int64)


def resample_probs_to_shape(probs: np.ndarray, target_shape: Sequence[int]) -> np.ndarray:
    """Linearly resample a 4D (C, D, H, W) probability map back to native 3D target_shape."""
    tgt = tuple(int(x) for x in target_shape)
    if probs.shape[1:] == tgt:
        out = np.clip(probs.astype(np.float32), 1e-6, 1.0)
        out /= out.sum(axis=0, keepdims=True)
        return out
    zf = [t / s for t, s in zip(tgt, probs.shape[1:])]
    out = np.stack([ndimage.zoom(probs[c], zoom=zf, order=1) for c in range(probs.shape[0])], axis=0)
    out = np.clip(out.astype(np.float32), 1e-6, 1.0)
    out /= out.sum(axis=0, keepdims=True)
    return out
