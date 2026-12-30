"""Control 6 (Very Strong 24-ch Competent Baseline): Causal 24-ch acoustic-gated RLS + SDF + EWMA (no capsule DP)."""
import cv2
import numpy as np
import torch
from scipy import ndimage
from scipy.special import expit
from .engine import expand_features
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
    return (ndimage.distance_transform_edt(mask) - ndimage.distance_transform_edt(~mask)).astype(np.float32)


def repair(images, teacher, restored, features, flow):
    """Strictly causal 24-ch acoustic-gated temporal-difference RLS + SDF smoothing (no capsule DP)."""
    n, h, w = images.shape
    Phi_all = expand_features(
        torch.from_numpy(images.astype(np.float32)),
        torch.from_numpy(features.astype(np.float32)),
    ).numpy().astype(np.float64)
    C = Phi_all.shape[1]

    H_mat = 12.0 * np.eye(C, dtype=np.float64)
    b_vec = np.zeros(C, dtype=np.float64)
    w_cur = np.zeros(C, dtype=np.float64)

    out = np.empty((n, h, w), dtype=np.float32)
    z_prev = None
    for t in range(n):
        m_t = (0.5 * (teacher[t] + restored[t])).astype(np.float64)
        X_t = Phi_all[t].reshape(C, -1)

        if t >= 1:
            m_pw = _warp_s(0.5 * (teacher[t - 1] + restored[t - 1]), flow[t - 1]).astype(np.float64)
            X_pw = _warp_c(Phi_all[t - 1].astype(np.float32), flow[t - 1]).reshape(C, -1).astype(np.float64)
            dm = (m_t - m_pw).ravel()
            dX = X_t - X_pw
            z_pred = _warp_s(z_prev, flow[t - 1]).astype(np.float64)
            band = (np.abs(z_pred) < 14.0).ravel().astype(np.float64)
            for s in (3.0, 1.0):
                res = dm + w_cur @ dX
                wt = band / (1.0 + (res / s) ** 2)
                w_cur = np.linalg.solve(H_mat + (dX * wt) @ dX.T, b_vec - (dX * wt) @ dm)
            res = dm + w_cur @ dX
            wt = band / (1.0 + (res / 1.0) ** 2)
            H_mat += (dX * wt) @ dX.T
            b_vec -= (dX * wt) @ dm
            w_cur = np.linalg.solve(H_mat, b_vec)

        L_corr = (m_t + (w_cur @ X_t).reshape(h, w)).astype(np.float32)
        if t >= 1:
            z_pw = _warp_s(z_prev, flow[t - 1])
            L_mix = 0.65 * L_corr + 0.35 * z_pw
        else:
            L_mix = L_corr

        sdf = _sdf_from_logit(cv2.GaussianBlur(L_mix, (0, 0), 0.9))
        z_hat = (0.45 * sdf + 0.55 * L_mix).astype(np.float32)
        out[t] = expit(z_hat).astype(np.float32)
        z_prev = z_hat
    return out
