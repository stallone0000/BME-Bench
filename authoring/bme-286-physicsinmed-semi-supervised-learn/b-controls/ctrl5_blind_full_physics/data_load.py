"""Blind full-physics reference prototype (fast vectorized implementation from CONTRACT.md).

Combines:
1. Exact separable discrete Gaussian PSF (radius = floor(4*sigma + 0.5), zero-padded).
2. Fast global shift search (dr_g, dc_g) in [-2, 2]^2 + differential per-organ abdominal
   respiratory row shift refinement (dr_resp_k in [-2, 2] for k in {0,1,2,3}).
3. Poisson variance-weighted + asymmetric focal-robust IRLS (downweighting positive
   abdominal focal hot-spot residuals) with gentle positive stabilization.
"""
import numpy as np
from scipy.ndimage import convolve1d


def _gkern(sigma: float) -> np.ndarray:
    if sigma <= 0.0:
        return np.array([1.0], dtype=np.float64)
    r = int(np.floor(4.0 * sigma + 0.5))
    if r <= 0:
        return np.array([1.0], dtype=np.float64)
    d = np.arange(-r, r + 1, dtype=np.float64)
    w = np.exp(-0.5 * (d / sigma) ** 2)
    return w / w.sum()


def _blur_batch(imgs: np.ndarray, kr: np.ndarray, kc: np.ndarray) -> np.ndarray:
    """Blur (K, 56, 40) array along axes 1 and 2."""
    tmp = convolve1d(imgs, kr, axis=1, mode="constant", cval=0.0)
    return convolve1d(tmp, kc, axis=2, mode="constant", cval=0.0)


def _shift_2d(img: np.ndarray, dr: int, dc: int) -> np.ndarray:
    if dr == 0 and dc == 0:
        return img
    h, w = img.shape
    out = np.zeros_like(img)
    rs0, rs1 = max(0, -dr), min(h, h - dr)
    cs0, cs1 = max(0, -dc), min(w, w - dc)
    if rs0 < rs1 and cs0 < cs1:
        out[rs0 + dr : rs1 + dr, cs0 + dc : cs1 + dc] = img[rs0:rs1, cs0:cs1]
    return out


def _shift_batch(imgs: np.ndarray, dr: int, dc: int) -> np.ndarray:
    if dr == 0 and dc == 0:
        return imgs
    _, h, w = imgs.shape
    out = np.zeros_like(imgs)
    rs0, rs1 = max(0, -dr), min(h, h - dr)
    cs0, cs1 = max(0, -dc), min(w, w - dc)
    if rs0 < rs1 and cs0 < cs1:
        out[:, rs0 + dr : rs1 + dr, cs0 + dc : cs1 + dc] = imgs[:, rs0:rs1, cs0:cs1]
    return out


def _solve_irls(
    A: np.ndarray,
    y: np.ndarray,
    w_pois: np.ndarray,
    sqrt_w: np.ndarray,
    reg_mat: np.ndarray,
    n_iter: int = 3,
):
    w = w_pois
    c = None
    for it in range(n_iter):
        Aw = A * w[:, None]
        H = Aw.T @ A + reg_mat
        g = Aw.T @ y
        c = np.linalg.solve(H, g)
        c = np.maximum(c, 0.08)
        resid = y - A @ c
        z = resid * sqrt_w
        if it + 1 < n_iter:
            scale = np.ones_like(z)
            pos = z > 2.0
            scale[pos] = (2.0 / z[pos]) ** 2
            neg = z < -3.0
            scale[neg] = 3.0 / np.abs(z[neg])
            w = w_pois * scale
    pos_l = np.where(z > 2.0, 4.0 * np.log1p(np.maximum(z - 2.0, 0.0) / 2.0) + 2.0, 0.5 * z * z)
    loss = float(np.sum(np.where(z >= 0.0, pos_l, np.where(z < -3.0, 3.0 * np.abs(z) - 4.5, 0.5 * z * z))))
    return c, loss


class Dose_Data:
    def __init__(self, ct, pet, mask, exposure, sigma, floor):
        self.ct, self.pet, self.mask = ct, pet, mask
        self.exposure, self.sigma, self.floor = exposure, sigma, floor
        self.image_list = range(len(ct))

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        ct = np.broadcast_to(self.ct[idx], self.mask[idx].shape)
        pet = np.broadcast_to(self.pet[idx], self.mask[idx].shape)
        mask = self.mask[idx]
        return np.stack((ct, pet, mask), axis=-1)

    def recover(self):
        n = len(self.ct)
        out = np.zeros((n, 10), dtype=np.float64)
        reg_mat = np.diag([1e-3, 1e-3, 1e-3, 8e-3, 8e-3, 1e-3, 2e-2])

        for i in range(n):
            ct = self.ct[i].astype(np.float64)
            m = self.mask[i].astype(np.float64)
            pet = self.pet[i].astype(np.float64)
            exp = max(float(self.exposure[i]), 1e-6)
            flr = float(self.floor[i])
            sr, sc = float(self.sigma[i, 0]), float(self.sigma[i, 1])
            kr, kc = _gkern(sr), _gkern(sc)

            y = (pet / exp - flr).ravel()
            var_y = np.maximum(pet, np.maximum(exp * flr, 1.0)).ravel() / (exp * exp)
            w_pois = 1.0 / np.maximum(var_y, 1e-6)
            sqrt_w = np.sqrt(w_pois)

            l_bg = np.maximum(0.0, ct - m.sum(axis=0))
            raw_t = np.concatenate([m, l_bg[None, :, :]], axis=0)  # (7, 56, 40)
            # Pre-blur once for fast shift search (exact in interior)
            blurred_0 = _blur_batch(raw_t, kr, kc)

            # Stage 1: Global shift search over (dr_g, dc_g) in [-2, 2]^2
            # Use non-abdominal + full templates via 2-iter robust IRLS
            best_g = (0, 0)
            best_loss = np.inf
            for dr_g in range(-2, 3):
                for dc_g in range(-2, 3):
                    A = _shift_batch(blurred_0, dr_g, dc_g).reshape(7, -1).T
                    _, loss = _solve_irls(A, y, w_pois, sqrt_w, reg_mat, n_iter=2)
                    if loss < best_loss:
                        best_loss = loss
                        best_g = (dr_g, dc_g)

            dr_g, dc_g = best_g
            # Pre-shift blurred_0 by dc_g horizontally once; then only row shifts vary!
            b_dc = _shift_batch(blurred_0, 0, dc_g)  # (7, 56, 40)
            row_cache = {}

            def get_rcol(k: int, dr: int) -> np.ndarray:
                key = (k, dr)
                col = row_cache.get(key)
                if col is None:
                    col = _shift_2d(b_dc[k], dr, 0).ravel()
                    row_cache[key] = col
                return col

            # Stage 2: Common abdominal respiratory row shift in [-2, 2]
            best_r_common = 0
            best_loss = np.inf
            A_base = np.empty((56 * 40, 7), dtype=np.float64)
            A_base[:, 4] = get_rcol(4, dr_g)
            A_base[:, 5] = get_rcol(5, dr_g)
            A_base[:, 6] = get_rcol(6, dr_g)

            for r_c in range(-2, 3):
                for k in (0, 1, 2, 3):
                    A_base[:, k] = get_rcol(k, dr_g + r_c)
                _, loss = _solve_irls(A_base, y, w_pois, sqrt_w, reg_mat, n_iter=3)
                if loss < best_loss:
                    best_loss = loss
                    best_r_common = r_c

            # Stage 3: Coordinate descent on per-organ abdominal respiratory shifts
            resp = [best_r_common, best_r_common, best_r_common, best_r_common]
            for k in (0, 1, 2, 3):
                A_base[:, k] = get_rcol(k, dr_g + resp[k])
            for _sweep in range(2):
                changed = False
                for k_abd in (0, 1, 2, 3):
                    cur_r = resp[k_abd]
                    best_r = cur_r
                    for cand_r in range(-2, 3):
                        if cand_r == cur_r:
                            continue
                        A_base[:, k_abd] = get_rcol(k_abd, dr_g + cand_r)
                        _, loss = _solve_irls(A_base, y, w_pois, sqrt_w, reg_mat, n_iter=3)
                        if loss < best_loss - 1e-6:
                            best_loss = loss
                            best_r = cand_r
                    resp[k_abd] = best_r
                    A_base[:, k_abd] = get_rcol(k_abd, dr_g + best_r)
                    if best_r != cur_r:
                        changed = True
                if not changed:
                    break

            # Final exact shift-then-blur + 6-iter IRLS
            shifts_r = [dr_g + resp[0], dr_g + resp[1], dr_g + resp[2], dr_g + resp[3], dr_g, dr_g, dr_g]
            shifted_raw = np.stack([_shift_2d(raw_t[k], shifts_r[k], dc_g) for k in range(7)], axis=0)
            A_final = _blur_batch(shifted_raw, kr, kc).reshape(7, -1).T
            c_final, _ = _solve_irls(A_final, y, w_pois, sqrt_w, reg_mat, n_iter=6)

            out[i, :7] = c_final
            out[i, 7] = float(ct.sum() / 1000.0)
            out[i, 8] = exp
            out[i, 9] = 0.5 * (sr + sc)
        return out
