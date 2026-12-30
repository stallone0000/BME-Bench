"""Multi-coil data consistency extension."""
import numpy as np
from physics import fft2c, ifft2c, im2row, row2im


def project(Krec, ksize, rank):
    """Complex patch subspace, with conjugate transpose on the right."""
    size_data = Krec.shape
    temp = im2row(Krec,ksize)
    size_temp = temp.shape
    A = np.reshape(temp,[size_temp[0],size_temp[1]*size_temp[2]],order = 'F')
    U,S,Vh = np.linalg.svd(A, full_matrices=False)
    A = (U[:,:rank] * S[:rank]) @ Vh[:rank]
    A = np.reshape(A,[size_temp[0],size_temp[1],size_temp[2]],order = 'F')
    return row2im(A,size_data,ksize)


# Editable implementation below
def _nav_init_affine(train, basis):
    y = train['y'].astype(np.complex128)
    nav = train['nav'].astype(np.complex128)
    times = train['times']
    frac = times / times[-1]
    h, w = y.shape[1], y.shape[2]
    S = nav.shape[1]
    nr = slice(h // 2 - 2, h // 2 + 3)
    nc = slice(w // 2 - 2, w // 2 + 3)
    B = basis[nr, nc].reshape(-1, 3)
    ref = y[:, nr, nc, :]
    p03 = np.zeros((S, 6), dtype=np.float64)
    P = np.zeros((4, S, 3), dtype=np.float64)
    lim6 = np.array([1.5, 2.0, 2.0, 1.5, 2.0, 2.0])
    A_aff = np.stack([1.0 - frac, frac], axis=-1)
    for s in range(1, S):
        z = np.sum(nav[:, s] * ref.conj(), axis=-1).reshape(4, 25)
        pe = np.zeros((4, 3))
        for e in range(4):
            ze = z[e]
            best_val, p = -1.0, np.zeros(3)
            for dr in (-1.5, -0.75, 0.0, 0.75, 1.5):
                for dc in (-1.5, -0.75, 0.0, 0.75, 1.5):
                    sc = np.sum(ze * np.exp(-1j * (B[:, 1] * dr + B[:, 2] * dc)))
                    if abs(sc) > best_val:
                        best_val = abs(sc)
                        p = np.array([np.clip(np.angle(sc), -1.5, 1.5), dr, dc])
            for _ in range(8):
                rv = ze * np.exp(-1j * (B @ p))
                g = np.imag(rv) @ B
                H = (B.T * np.maximum(np.real(rv), 0.0)) @ B + 1e-8 * np.eye(3)
                p = np.clip(p + np.linalg.solve(H, g), [-1.5, -2.0, -2.0], [1.5, 2.0, 2.0])
            pe[e] = p
        ab, _, _, _ = np.linalg.lstsq(A_aff, pe, rcond=None)
        cur = np.clip(ab.reshape(6), -lim6, lim6)
        for _ in range(8):
            g = np.zeros(6)
            H = 1e-8 * np.eye(6)
            for e in range(4):
                a = frac[e]
                p_cur = (1.0 - a) * cur[:3] + a * cur[3:]
                rv = z[e] * np.exp(-1j * (B @ p_cur)) / (train['nav_noise'][e] ** 2)
                Je = np.hstack([(1.0 - a) * B, a * B])
                g += np.imag(rv) @ Je
                H += (Je.T * np.maximum(np.real(rv), 0.0)) @ Je
            cur = np.clip(cur + np.linalg.solve(H, g), -lim6, lim6)
        p03[s] = cur
        for e in range(4):
            P[e, s] = (1.0 - frac[e]) * cur[:3] + frac[e] * cur[3:]
    return P, p03


class Receiver:
    def __init__(self, scan, basis):
        self.scan = scan
        self.basis = basis
        sh = scan['shared']
        if 'P' not in sh:
            sh['basis'] = basis.astype(np.float64)
            sh['P'], sh['p03'] = _nav_init_affine(scan['train'], sh['basis'])
            sh['inlier'] = np.broadcast_to(scan['train']['shot'][:, :, :, None] >= 0, scan['train']['y'].shape).copy()
            sh['sense_sol'] = {}

    def update(self, gen, sigma, step, stage, correct):
        e = self.scan['echo']
        sh = self.scan['shared']
        train = self.scan['train']
        frac = train['times'] / train['times'][-1]
        S = train['nav'].shape[1]
        lim6 = np.array([1.5, 2.0, 2.0, 1.5, 2.0, 2.0])

        # Joint affine multi-echo Gauss-Newton shot refinement
        if e == 0 and stage == 0 and (not correct) and step in (3, 7, 12, 17, 21, 23):
            props = self.scan['proposals'].astype(np.complex128)
            y_all = train['y'].astype(np.complex128)
            shot_all = train['shot']
            noise_all = train['noise']
            p03 = sh['p03']
            for s in range(1, S):
                for _ in range(4):
                    g = np.zeros(6)
                    H = 1e-8 * np.eye(6)
                    for ee in range(4):
                        m = (shot_all[ee] == s)
                        if not np.any(m):
                            continue
                        a = frac[ee]
                        pe = (1.0 - a) * p03[s, :3] + a * p03[s, 3:]
                        Bs = sh['basis'][m]
                        ys = y_all[ee, m]
                        gs = props[ee, m]
                        inv_v = 1.0 / (noise_all[ee] ** 2)
                        mod = np.exp(1j * (Bs @ pe))[:, None]
                        z = np.abs(ys - gs * mod) / noise_all[ee][None, :]
                        med = float(np.median(z)) + 1e-6
                        thr = max(4.2, 3.8 * med)
                        w_eff = np.where(z <= thr, 1.0, 0.0) * inv_v[None, :]
                        cross = np.sum(w_eff * (ys * np.conj(gs * mod)), axis=1)
                        Je = np.hstack([(1.0 - a) * Bs, a * Bs])
                        g += np.imag(cross) @ Je
                        H += (Je.T * np.maximum(np.real(cross), 0.0)) @ Je
                    p03[s] = np.clip(p03[s] + np.linalg.solve(H, g), -lim6, lim6)
            for ee in range(4):
                sh['P'][ee] = (1.0 - frac[ee]) * p03[:, :3] + frac[ee] * p03[:, 3:]

        p = sh['P'][e].copy()
        y = self.scan['y'].astype(np.complex128)
        shot = self.scan['shot']
        noise = self.scan['noise']
        gen64 = gen.astype(np.complex128)

        active = shot >= 0
        ang = np.einsum('ij,ij->i', sh['basis'][active], p[shot[active]])
        target = y[active] * np.exp(-1j * ang)[:, None]
        res = np.abs(target - gen64[active]) / noise[None, :]
        is_ref = (shot[active] == 0)[:, None]
        if step >= 3:
            periph_res = res[~is_ref[:, 0]]
            med = float(np.median(periph_res)) + 1e-6 if periph_res.size else 1.0
            thr = max(4.5, 4.0 * med) if step >= 8 else max(7.0, 5.0 * med)
            keep = np.where(is_ref, True, res <= thr)
            inl = np.zeros(gen.shape, dtype=bool)
            inl[active] = keep
            sh['inlier'][e] = inl
            w_out = keep.astype(np.float64)
        else:
            w_out = np.ones_like(res)

        gain = np.zeros(gen.shape, dtype=np.float64)
        base_g = 0.0 if (step == 24 and stage == 2 and correct) else (0.5 if step >= 22 else 0.9)
        gain[active] = np.clip(base_g * w_out, 0.0, 1.0)
        return p, gain
