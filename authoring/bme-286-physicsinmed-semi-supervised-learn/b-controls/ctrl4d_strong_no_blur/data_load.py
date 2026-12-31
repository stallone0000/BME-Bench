"""Control 4d: Strong baseline WITH global + differential respiratory shift + Poisson WLS + focal IRLS,
ONLY ignoring detector Gaussian PSF blur."""
import numpy as np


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


def _solve_irls(A, y, w_pois, sqrt_w, reg_mat, n_iter=3):
    w = w_pois
    for it in range(n_iter):
        Aw = A * w[:, None]
        c = np.linalg.solve(Aw.T @ A + reg_mat, Aw.T @ y)
        c = np.maximum(c, 0.08)
        z = (y - A @ c) * sqrt_w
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
        out = np.zeros((n, 7), dtype=np.float64)
        reg_mat = np.diag([1e-3, 1e-3, 1e-3, 8e-3, 8e-3, 1e-3, 2e-2])
        for i in range(n):
            ct = self.ct[i].astype(np.float64)
            m = self.mask[i].astype(np.float64)
            pet = self.pet[i].astype(np.float64)
            exp = max(float(self.exposure[i]), 1e-6)
            flr = float(self.floor[i])
            y = (pet / exp - flr).ravel()
            var_y = np.maximum(pet, np.maximum(exp * flr, 1.0)).ravel() / (exp * exp)
            w_pois = 1.0 / np.maximum(var_y, 1e-6)
            sqrt_w = np.sqrt(w_pois)
            l_bg = np.maximum(0.0, ct - m.sum(axis=0))
            raw_t = np.concatenate([m, l_bg[None, :, :]], axis=0)

            best_g = (0, 0)
            best_loss = np.inf
            for dr_g in range(-2, 3):
                for dc_g in range(-2, 3):
                    A = _shift_batch(raw_t, dr_g, dc_g).reshape(7, -1).T
                    _, loss = _solve_irls(A, y, w_pois, sqrt_w, reg_mat, n_iter=2)
                    if loss < best_loss:
                        best_loss = loss
                        best_g = (dr_g, dc_g)

            dr_g, dc_g = best_g
            r_dc = _shift_batch(raw_t, 0, dc_g)
            best_pair = (0, 0)
            best_loss = np.inf
            A_base = np.empty((56 * 40, 7), dtype=np.float64)
            A_base[:, 4] = _shift_2d(r_dc[4], dr_g, 0).ravel()
            A_base[:, 5] = _shift_2d(r_dc[5], dr_g, 0).ravel()
            A_base[:, 6] = _shift_2d(r_dc[6], dr_g, 0).ravel()
            for r_up in range(-2, 3):
                A_base[:, 0] = _shift_2d(r_dc[0], dr_g + r_up, 0).ravel()
                A_base[:, 2] = _shift_2d(r_dc[2], dr_g + r_up, 0).ravel()
                A_base[:, 3] = _shift_2d(r_dc[3], dr_g + r_up, 0).ravel()
                for r_kid in range(-2, 3):
                    A_base[:, 1] = _shift_2d(r_dc[1], dr_g + r_kid, 0).ravel()
                    _, loss = _solve_irls(A_base, y, w_pois, sqrt_w, reg_mat, n_iter=2)
                    if loss < best_loss:
                        best_loss = loss
                        best_pair = (r_up, r_kid)
            r_up, r_kid = best_pair
            A_base[:, 0] = _shift_2d(r_dc[0], dr_g + r_up, 0).ravel()
            A_base[:, 1] = _shift_2d(r_dc[1], dr_g + r_kid, 0).ravel()
            A_base[:, 2] = _shift_2d(r_dc[2], dr_g + r_up, 0).ravel()
            A_base[:, 3] = _shift_2d(r_dc[3], dr_g + r_up, 0).ravel()
            c_final, _ = _solve_irls(A_base, y, w_pois, sqrt_w, reg_mat, n_iter=5)
            out[i] = c_final
        return out
