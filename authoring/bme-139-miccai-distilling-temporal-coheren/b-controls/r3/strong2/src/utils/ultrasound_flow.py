import numpy as np
import torch
import cv2
from scipy import ndimage
from scipy.ndimage import gaussian_filter, map_coordinates


def preprocess_ultrasound_for_flow(img):
    img_denoised = cv2.bilateralFilter((img * 255).astype(np.uint8), 9, 75, 75).astype(np.float32) / 255.0
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_enhanced = clahe.apply((img_denoised * 255).astype(np.uint8)).astype(np.float32) / 255.0
    img_smooth = cv2.GaussianBlur(img_enhanced, (3, 3), 0.5)
    return img_smooth


def _normalize(im, s):
    sm = gaussian_filter(im.astype(np.float64), s)
    hp = sm - gaussian_filter(sm, 6.0)
    return hp / np.sqrt(gaussian_filter(hp * hp, 6.0) + 1e-4)


def _basis(shape):
    y, x = np.indices(shape, dtype=np.float64)
    X, Y = (x - x.mean()) / 40.0, (y - y.mean()) / 40.0
    return np.stack([np.ones_like(X), X, Y, X * X, X * Y, Y * Y], -1).reshape(-1, 6), x, y


def _dis(a, b):
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setUseSpatialPropagation(True)
    u8 = lambda im: np.clip((im - im.min()) / (np.ptp(im) + 1e-9) * 255, 0, 255).astype(np.uint8)
    return dis.calc(u8(a), u8(b), None).astype(np.float64)


def _pair(a, b, F, x, y):
    """Quadratic current-grid displacement such that b(p) ~ a(p - d(p))."""
    shape = a.shape
    na, nb = _normalize(a, 1.0), _normalize(b, 1.0)
    # Dense backward DIS flow from current to previous gives p -> p + f, so d = -f.
    back = -_dis(nb, na).reshape(-1, 2)
    fwd = _dis(na, nb)
    # Forward-backward consistency weights for the robust polynomial fit.
    fu = map_coordinates(fwd[..., 0], [y - back[:, 1].reshape(shape), x - back[:, 0].reshape(shape)], order=1, mode='nearest')
    fv = map_coordinates(fwd[..., 1], [y - back[:, 1].reshape(shape), x - back[:, 0].reshape(shape)], order=1, mode='nearest')
    cons = np.hypot(fu.ravel() - back[:, 0], fv.ravel() - back[:, 1])
    wgt = 1.0 / (1.0 + (cons / 0.5) ** 2)
    coef = np.zeros((6, 2))
    for _ in range(6):
        res = back - F @ coef
        r = np.hypot(res[:, 0], res[:, 1])
        ww = wgt / (1.0 + (r / 0.6) ** 2)
        A = F.T * ww
        coef = np.linalg.solve(A @ F + 1e-3 * np.eye(6), A @ back)
    w = coef.T.reshape(-1).copy()  # 12 params, u then v
    # Multiscale robust Gauss-Newton refinement on local-contrast images.
    for sigma, steps in ((1.6, 6), (1.0, 6), (0.6, 5)):
        pa, pb = _normalize(a, sigma), _normalize(b, sigma)
        gy, gx = np.gradient(pa)
        scale = None
        for _ in range(steps):
            u = (F @ w[:6]).reshape(shape)
            v = (F @ w[6:]).reshape(shape)
            yy, xx = y - v, x - u
            warp = lambda im: map_coordinates(im, [yy, xx], order=1, mode='nearest').ravel()
            err = warp(pa) - pb.ravel()
            if scale is None:
                scale = 1.4826 * np.median(np.abs(err)) + 1e-6
            J = np.concatenate([-F * warp(gx)[:, None], -F * warp(gy)[:, None]], 1)
            inside = ((xx > 1) & (yy > 1) & (xx < shape[1] - 2) & (yy < shape[0] - 2)).ravel()
            rw = inside / (1.0 + (err / scale) ** 2)
            JT = J.T * rw
            delta = np.linalg.solve(JT @ J + 0.02 * np.eye(12), -(JT @ err))
            w += 0.85 * delta
            if np.abs(delta).max() < 1e-3:
                break
    return np.stack([(F @ w[:6]).reshape(shape), (F @ w[6:]).reshape(shape)])


def register(images):
    """Return current-grid displacements for consecutive pairs."""
    images = np.asarray(images, dtype=np.float64)
    F, x, y = _basis(images.shape[1:])
    out = [_pair(a, b, F, x, y) for a, b in zip(images, images[1:])]
    return np.clip(np.asarray(out), -24, 24).astype(np.float32)
