"""Control 5: Round 0 winning strategy (motion + PSF + IRLS focus rejection, NO R/C/L calibration or nonlinear basis)."""
import numpy as np


def _gaussian_1d_mat(n: int, sigma: float) -> np.ndarray:
    s = max(float(sigma), 1e-3)
    rad = int(np.floor(4.0 * s + 0.5))
    offsets = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-0.5 * (offsets / s) ** 2)
    k /= k.sum()
    idx = np.arange(n)
    diff = idx[:, None] - idx[None, :] + rad
    valid = (diff >= 0) & (diff < len(k))
    M = np.zeros((n, n), dtype=np.float64)
    M[valid] = k[diff[valid]]
    return M


def _shifted_blur_mats(n: int, sigma: float, shifts: range) -> dict[int, np.ndarray]:
    G = _gaussian_1d_mat(n, sigma)
    out = {}
    for d in shifts:
        M = np.zeros((n, n), dtype=np.float64)
        q0 = max(0, -d)
        q1 = min(n, n - d)
        if q1 > q0:
            M[:, q0:q1] = G[:, q0 + d : q1 + d]
        out[d] = M
    return out


def _solve_wls_pos(A: np.ndarray, y: np.ndarray, w: np.ndarray, ridge: float = 1e-5) -> np.ndarray:
    Aw = A * w[:, None]
    G = Aw.T @ A
    G[np.diag_indices_from(G)] += ridge
    rhs = Aw.T @ y
    try:
        c = np.linalg.solve(G, rhs)
    except np.linalg.LinAlgError:
        c = np.linalg.lstsq(G, rhs, rcond=None)[0]
    if np.all(c >= 0.0):
        return c
    c = np.maximum(c, 0.0)
    diag = np.maximum(np.diag(G), 1e-12)
    for _ in range(15):
        for j in range(len(c)):
            r = rhs[j] - (G[j] @ c - G[j, j] * c[j])
            c[j] = max(0.0, r / diag[j])
    return c


_ABD_FLAT = np.zeros((56, 40), dtype=bool)
_ABD_FLAT[20:42, 6:34] = True
_ABD_FLAT = _ABD_FLAT.ravel()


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
        n = len(self)
        out = np.zeros((n, 7), dtype=np.float64)
        for i in range(n):
            ct = np.asarray(self.ct[i], dtype=np.float64)
            pet = np.asarray(self.pet[i], dtype=np.float64)
            mask = np.asarray(self.mask[i], dtype=np.float64)
            exp = max(float(self.exposure[i]), 1e-4)
            flr = max(float(self.floor[i]), 1e-4)
            sr, sc = float(self.sigma[i, 0]), float(self.sigma[i, 1])

            m_bg = np.maximum(ct - mask.sum(axis=0), 0.0)
            Mr = _shifted_blur_mats(56, sr, range(-4, 5))
            Mc = _shifted_blur_mats(40, sc, range(-2, 3))
            all_m = np.concatenate([mask, m_bg[None]], axis=0)
            col_b = {dc: np.einsum("krc,cj->krj", all_m, Mc[dc].T) for dc in range(-2, 3)}
            cache = {}

            def get_ch(k, dr, dc):
                key = (k, dr, dc)
                v = cache.get(key)
                if v is None:
                    v = (Mr[dr] @ col_b[dc][k]).ravel()
                    cache[key] = v
                return v

            # Round-0 strategy: nominal exposure & floor ONLY (no R, C, L sensitivity/fault modeling)
            y_sig = pet.ravel() / exp - flr
            w0 = 1.0 / np.maximum(pet.ravel() + exp * flr, 4.0)
            inv_s = exp / np.sqrt(np.maximum(pet.ravel() + exp * flr, 4.0))

            best_l, dr0_b, dc0_b = np.inf, 0, 0
            for dr0 in range(-2, 3):
                for dc0 in range(-2, 3):
                    A = np.column_stack([get_ch(k, dr0, dc0) for k in range(7)])
                    c = _solve_wls_pos(A, y_sig, w0, ridge=1e-4)
                    az = np.abs((y_sig - A @ c) * inv_s)
                    l = float(np.sum(np.where(az <= 2.5, 0.5 * az * az, 2.5 * (az - 1.25))))
                    if l < best_l:
                        best_l, dr0_b, dc0_b = l, dr0, dc0

            best_l, da_b, dk_b, c_best = np.inf, 0, 0, np.ones(7)
            for da in range(-2, 3):
                for dk in range(-2, 3):
                    A = np.column_stack((
                        get_ch(0, dr0_b + da, dc0_b), get_ch(1, dr0_b + dk, dc0_b),
                        get_ch(2, dr0_b + da, dc0_b), get_ch(3, dr0_b + da, dc0_b),
                        get_ch(4, dr0_b, dc0_b), get_ch(5, dr0_b, dc0_b), get_ch(6, dr0_b, dc0_b),
                    ))
                    c = _solve_wls_pos(A, y_sig, w0, ridge=1e-4)
                    z = (y_sig - A @ c) * inv_s
                    az = np.abs(np.where((z > 2.0) & _ABD_FLAT, 2.0 + 0.2 * (z - 2.0), z))
                    l = float(np.sum(np.where(az <= 2.5, 0.5 * az * az, 2.5 * (az - 1.25))))
                    if l < best_l:
                        best_l, da_b, dk_b, c_best = l, da, dk, c

            A = np.column_stack((
                get_ch(0, dr0_b + da_b, dc0_b), get_ch(1, dr0_b + dk_b, dc0_b),
                get_ch(2, dr0_b + da_b, dc0_b), get_ch(3, dr0_b + da_b, dc0_b),
                get_ch(4, dr0_b, dc0_b), get_ch(5, dr0_b, dc0_b), get_ch(6, dr0_b, dc0_b),
            ))
            c_cur = c_best.copy()
            for _ in range(5):
                Bh = np.maximum(A @ c_cur, 0.0)
                vs = np.maximum(exp * (Bh + flr), 1.5) / (exp ** 2)
                z = (y_sig - Bh) / np.sqrt(vs)
                rw = np.where((z > 2.0) & _ABD_FLAT, 1.0 / (1.0 + (z - 1.5) ** 2), np.where(np.abs(z) > 2.5, 2.5 / np.abs(z), 1.0))
                c_cur = _solve_wls_pos(A, y_sig, rw / vs, ridge=1e-6)
            out[i] = np.maximum(c_cur, 0.05)
        return out
