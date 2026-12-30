"""Strong classical 3D physical-mm resampling + per-scan HU calibration + multi-scale features."""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np
from scipy import ndimage


def get_target_spacing_from_fingerprint(global_fp: Dict[str, Any]) -> Tuple[float, float, float]:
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
    vol = np.asarray(hu, dtype=np.float32)
    orig_shape = tuple(int(x) for x in vol.shape)
    sp = tuple(float(s) for s in spacing)
    tgt_sp = get_target_spacing_from_fingerprint(global_fp)

    # Physical-mm resampling to target_spacing
    zf = [s / t for s, t in zip(sp, tgt_sp)]
    if any(abs(z - 1.0) > 0.03 for z in zf):
        vol_r = ndimage.zoom(vol, zoom=zf, order=1).astype(np.float32)
    else:
        vol_r = vol

    # Classical per-scan affine HU calibration using air (p05 -> -1000) and soft tissue (p88 -> +55)
    p_air = float(np.percentile(vol_r, 5.0))
    p_st = float(np.percentile(vol_r, 88.0))
    span = max(p_st - p_air, 300.0)
    cal = ((vol_r - p_air) / span) * 1055.0 - 1000.0
    v_norm = np.clip((cal + 400.0) / 400.0, -2.5, 2.5).astype(np.float32)

    g1 = ndimage.gaussian_filter(v_norm, sigma=0.8)
    g2 = ndimage.gaussian_filter(v_norm, sigma=1.8)
    g3 = ndimage.gaussian_filter(v_norm, sigma=3.0)
    grad = ndimage.gaussian_gradient_magnitude(v_norm, sigma=0.9)
    loc_mean = ndimage.uniform_filter(v_norm, size=3)
    loc_std = np.sqrt(np.maximum(ndimage.uniform_filter((v_norm - loc_mean) ** 2, size=3), 1e-6))

    # Lung window & soft-tissue window cues + anatomical thoracic distance maps
    lung_win = np.clip((cal + 600.0) / 400.0, -1.5, 1.5).astype(np.float32)
    soft_win = np.clip((cal - 10.0) / 120.0, -2.0, 2.0).astype(np.float32)

    D, H, W = vol_r.shape
    zz = np.broadcast_to(np.linspace(-1.0, 1.0, D, dtype=np.float32)[:, None, None], (D, H, W))
    yy = np.broadcast_to(np.linspace(-1.0, 1.0, H, dtype=np.float32)[None, :, None], (D, H, W))
    xx = np.broadcast_to(np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, None, :], (D, H, W))
    r_ax = np.sqrt(yy * yy + xx * xx)

    eff_sp = [float(t) for t in tgt_sp]
    body_est = ndimage.binary_fill_holes(cal > -850.0)
    skin_edt = ndimage.distance_transform_edt(body_est, sampling=eff_sp).astype(np.float32) / 10.0
    bone_est = cal > 220.0
    bone_edt = (ndimage.distance_transform_edt(~bone_est, sampling=eff_sp).astype(np.float32) if bone_est.any() else np.full((D, H, W), 12.0, dtype=np.float32)) / 15.0
    aerated = (cal < -240.0) & (cal > -930.0) & body_est
    dist_aer = (ndimage.distance_transform_edt(~aerated, sampling=eff_sp).astype(np.float32) if aerated.any() else np.full((D, H, W), 15.0, dtype=np.float32)) / 15.0
    dep_pleura = ((skin_edt >= 0.25) & (~bone_est)).astype(np.float32) * np.clip((yy - 0.05) / 0.65, 0.0, 1.0) * np.clip((np.abs(xx) - 0.08) / 0.35, 0.0, 1.0) * np.exp(-((dist_aer * 15.0) / 6.0) ** 2)

    feats = np.stack([v_norm, g1, g2, g3, grad, loc_std, lung_win, soft_win, skin_edt, np.minimum(bone_edt, 1.0), np.minimum(dist_aer, 1.0), dep_pleura, zz, yy, np.abs(xx), r_ax], axis=0).astype(np.float32)
    return feats, orig_shape


def resample_label_to_shape(label: np.ndarray, target_shape: Sequence[int]) -> np.ndarray:
    lbl = np.asarray(label, dtype=np.int64)
    tgt = tuple(int(x) for x in target_shape)
    if lbl.shape == tgt:
        return lbl
    zf = [t / s for t, s in zip(tgt, lbl.shape)]
    return ndimage.zoom(lbl, zoom=zf, order=0).astype(np.int64)


def resample_probs_to_shape(probs: np.ndarray, target_shape: Sequence[int]) -> np.ndarray:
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
