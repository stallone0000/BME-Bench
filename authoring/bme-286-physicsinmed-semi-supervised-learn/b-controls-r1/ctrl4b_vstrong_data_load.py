"""Control 4b: ultra-strong competent heuristic baseline (median-polish R/C + global shift + PSF WLS, no differential motion/cold-module masking/joint Fisher/focus rejection)."""
import numpy as np
from scipy.ndimage import gaussian_filter


def _shift2d(img, dr, dc):
    if dr == 0 and dc == 0:
        return img
    h, w = img.shape
    out = np.zeros_like(img)
    rs0, rs1 = max(0, -dr), min(h, h - dr)
    cs0, cs1 = max(0, -dc), min(w, w - dc)
    if rs1 > rs0 and cs1 > cs0:
        out[rs0 + dr : rs1 + dr, cs0 + dc : cs1 + dc] = img[rs0:rs1, cs0:cs1]
    return out


def _blocks(a):
    return a.reshape(14, 4, 10, 4).sum(axis=(1, 3))


def _expand(b):
    return np.repeat(np.repeat(b, 4, axis=0), 4, axis=1)


def _median_polish_rc(obs, exp_model):
    z = np.log((_blocks(obs) + 0.1) / (_blocks(exp_model) + 0.1))
    col = np.zeros((1, 10), dtype=np.float64)
    for _ in range(4):
        row = np.median(z - col, axis=1, keepdims=True)
        col = np.median(z - row, axis=0, keepdims=True)
    row = np.clip(row - row.mean(), -0.8, 0.8)
    col = np.clip(col - col.mean(), -0.8, 0.8)
    return _expand(np.exp(row + col))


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
            fields = np.concatenate([mask, m_bg[None]], axis=0)
            blurred = np.stack([gaussian_filter(fields[k], (sr, sc), mode="constant") for k in range(7)], axis=0)
            sig = pet / exp

            # Global shift search only (no differential respiratory motion), 2 rounds of median-polish R/C
            gain = np.ones_like(pet)
            best_c = np.ones(7, dtype=np.float64)
            best_A = blurred.reshape(7, -1).T
            for _it in range(2):
                net = (sig / gain - flr).ravel()
                w = 1.0 / np.maximum(pet.ravel() + exp * flr, 4.0)
                best_loss = np.inf
                for dr in range(-2, 3):
                    for dc in range(-2, 3):
                        A = np.column_stack([_shift2d(blurred[k], dr, dc).ravel() for k in range(7)])
                        Aw = A * w[:, None]
                        G = Aw.T @ A + np.eye(7) * 1e-4
                        c = np.maximum(np.linalg.solve(G, Aw.T @ net), 0.05)
                        r = net - A @ c
                        loss = float(np.dot(w * r, r))
                        if loss < best_loss:
                            best_loss, best_c, best_A = loss, c, A
                model = (best_A @ best_c).reshape(56, 40) + flr
                gain = _median_polish_rc(sig, model)
            out[i] = np.maximum(best_c, 0.05)
        return out
