"""Control 4 (Strong Competent Baseline): Causal 12-channel RLS + bright-ridge contour + EWMA."""
import cv2
import numpy as np
import torch
from scipy import ndimage
from scipy.special import expit
from .utils.util import warp_image_with_flow, warp_feature_with_flow


def _warp_s(arr, fl):
    return warp_image_with_flow(
        torch.from_numpy(arr[None, None].astype(np.float32)),
        torch.from_numpy(fl[None].astype(np.float32)),
    )[0, 0].numpy()


def _warp_c(arr, fl):
    return warp_feature_with_flow(
        torch.from_numpy(arr[None].astype(np.float32)),
        torch.from_numpy(fl[None].astype(np.float32)),
    )[0].numpy()


def _sdf_from_logit(z):
    mask = z > 0.0
    if not mask.any() or mask.all():
        return z.astype(np.float32)
    lbl, n = ndimage.label(mask)
    if n > 1:
        sizes = ndimage.sum(mask, lbl, range(1, n + 1))
        mask = lbl == (int(np.argmax(sizes)) + 1)
    mask = ndimage.binary_fill_holes(mask)
    d_in = ndimage.distance_transform_edt(mask)
    d_out = ndimage.distance_transform_edt(~mask)
    return (d_in - d_out).astype(np.float32)


def repair(images, teacher, restored, features, flow):
    """Strictly causal 12-channel (non-acoustic-gated) RLS + SDF smoothing + EWMA."""
    n, h, w = images.shape
    C = features.shape[1]  # 12 channels only (ignores 24-ch acoustic_gate interaction!)
    H_mat = 15.0 * np.eye(C, dtype=np.float64)
    b_vec = np.zeros(C, dtype=np.float64)
    w_cur = np.zeros(C, dtype=np.float64)

    out = np.empty((n, h, w), dtype=np.float32)
    z_prev = None
    for t in range(n):
        m_t = (0.5 * (teacher[t] + restored[t])).astype(np.float64)
        X_t = features[t].reshape(C, -1).astype(np.float64)

        if t >= 1:
            m_pw = _warp_s(0.5 * (teacher[t - 1] + restored[t - 1]), flow[t - 1]).astype(np.float64)
            X_pw = _warp_c(features[t - 1], flow[t - 1]).reshape(C, -1).astype(np.float64)
            dm = (m_t - m_pw).ravel()
            dX = X_t - X_pw
            z_pred = _warp_s(z_prev, flow[t - 1]).astype(np.float64)
            band = (np.abs(z_pred) < 12.0).ravel().astype(np.float64)
            res = dm + w_cur @ dX
            wt = band / (1.0 + (res / 1.2) ** 2)
            H_mat += (dX * wt) @ dX.T
            b_vec -= (dX * wt) @ dm
            w_cur = np.linalg.solve(H_mat, b_vec)

        L_corr = (m_t + (w_cur @ X_t).reshape(h, w)).astype(np.float32)
        if t >= 1:
            z_pw = _warp_s(z_prev, flow[t - 1])
            L_mix = 0.55 * L_corr + 0.45 * z_pw
        else:
            L_mix = L_corr

        # Re-distance to SDF and mildly blend
        sdf = _sdf_from_logit(cv2.GaussianBlur(L_mix, (0, 0), 1.0))
        z_hat = (0.55 * sdf + 0.45 * L_mix).astype(np.float32)
        out[t] = expit(z_hat).astype(np.float32)
        z_prev = z_hat
    return out
