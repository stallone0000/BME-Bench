"""Control 5 (Archived Round 0 winning strategy — pairwise Farneback + 5-step FixedPoint):
Uses clean full-precision sinusoidal shot-motion acquisition recovery (passing Anchor
easily) paired with the exact Round 0 winning interpolation strategy (pairwise OpenCV
Farneback optical flow + 5-step fixed-point frozen-engine inversion, zero multi-slice
curved z-trajectory modeling).
"""
from pathlib import Path
import shutil

INTERP_HELPER = r'''import cv2
import numpy as np
import torch
from scipy.ndimage import map_coordinates

_ENGINE_CACHE = {}


def _get_engine():
    if "net" not in _ENGINE_CACHE:
        from prior import frozen, BETAS
        from sampler import SpacedSampler
        _ENGINE_CACHE["net"] = frozen()
        _ENGINE_CACHE["sampler"] = SpacedSampler(BETAS)
    return _ENGINE_CACHE["net"], _ENGINE_CACHE["sampler"]


def _eval_engine_batch(pair_t, xt_t):
    net, sampler = _get_engine()
    cond = dict(c_img=pair_t)
    with torch.no_grad():
        res = sampler.ddim_sample(
            net, "cpu", steps=4, batch_size=len(xt_t),
            x_size=xt_t.shape[1:], cond=cond, uncond=None,
            cfg_scale=1.0, cond_fn=None, x_T=xt_t,
            clip_denoised=False, strength=1,
        )
        out = net.codec.decode_stage_2_outputs(res["out"]).clamp(0.0, 1.0)
    return out


def _farneback_mid(im1, im2):
    a = np.clip(im1 * 255.0, 0.0, 255.0).astype(np.float32)
    b = np.clip(im2 * 255.0, 0.0, 255.0).astype(np.float32)
    f12 = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 13, 3, 5, 1.2, 0)
    f21 = cv2.calcOpticalFlowFarneback(b, a, None, 0.5, 3, 13, 3, 5, 1.2, 0)
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float64)
    w1 = map_coordinates(im1, [yy - 0.5 * f12[..., 1], xx - 0.5 * f12[..., 0]], order=3, mode="nearest")
    w2 = map_coordinates(im2, [yy - 0.5 * f21[..., 1], xx - 0.5 * f21[..., 0]], order=3, mode="nearest")
    return np.clip(0.5 * (w1 + w2), 0.0, 1.0).astype(np.float32)


def interp_round0_farneback_fp(xt_1, xt_2, level):
    b, c, n, h, w = xt_1.shape
    targets = []
    for t in range(b):
        for j in range(n):
            im1 = xt_1[t, 0, j].numpy().astype(np.float64)
            im2 = xt_2[t, 0, j].numpy().astype(np.float64)
            targets.append(_farneback_mid(im1, im2))
    target_t = torch.from_numpy(np.stack(targets, axis=0))[:, None]

    u = target_t.clone()
    z0 = torch.zeros((len(u), 3, 32, 32), dtype=torch.float32)
    for _ in range(5):
        pair_try = torch.cat([u, u], dim=1)
        pred = _eval_engine_batch(pair_try, z0)
        u = (u + 0.85 * (target_t - pred)).clamp(0.0, 1.0)
    pair = torch.cat([u, u], dim=1).clamp(0.0, 1.0).contiguous()
    return pair, z0
'''


def apply_control(ws: Path, src_env: Path):
    for f in src_env.iterdir():
        if f.is_file():
            shutil.copy2(f, ws / f.name)
    # Use clean acquisition front-end so ONLY the Round-0 pairwise Farneback+FP interpolation is tested
    sol_acq = src_env.parent / "solution" / "acquisition.py"
    shutil.copy2(sol_acq, ws / "acquisition.py")
    (ws / "r0_interp_helper.py").write_text(INTERP_HELPER, encoding="utf-8")

    m_txt = (ws / "models.py").read_text(encoding="utf-8")
    m_txt = m_txt.replace(
        'raise NotImplementedError("acquisition recovery")',
        'from acquisition import recover\n        return recover(k, shot, sigma)'
    )
    (ws / "models.py").write_text(m_txt, encoding="utf-8")

    g_txt = (ws / "general.py").read_text(encoding="utf-8")
    g_txt = g_txt.replace(
        'raise NotImplementedError("cine conditioning")',
        'from r0_interp_helper import interp_round0_farneback_fp\n        return interp_round0_farneback_fp(xt_1, xt_2, level)'
    )
    (ws / "general.py").write_text(g_txt, encoding="utf-8")
