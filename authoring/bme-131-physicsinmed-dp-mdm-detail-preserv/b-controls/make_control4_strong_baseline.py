"""Control 4: Strong Competent Baseline (bug-free full classical parallel-imaging + IRLS + outlier rejection).
Implements:
- Central-5x5 navigator initialization + per-echo robust IRLS Gauss-Newton peripheral shot calibration
  (enforcing exact zero reference and [1.5, 2, 2] bounds)
- Adaptive MAD + noise-scaled Huber/Tukey interference rejection on peripheral main bins
- Inverse-variance-weighted multi-coil Conjugate Gradient SENSE (CG-SENSE) per echo with mild Tikhonov
  regularization and air-threshold cleanup
- Strictly passes 100% of integrity, determinism, memory, runtime, and Inlier checks
- Lacks ONLY the coupled multi-echo water-fat-B0-R2* temporal physics model and affine echo-train drift coupling.
"""
import pathlib

ENV_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-131-physicsinmed-dp-mdm-detail-preserv/environment")

def write_control(out_dir):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for fn in ("engine.py", "physics.py"):
        (out / fn).write_bytes((ENV_DIR / fn).read_bytes())

    samp_pref = (ENV_DIR / "sampling.py").read_bytes()[:1278]
    sake_pref = (ENV_DIR / "SAKE.py").read_bytes()[:624]

    samp_body = b'''def _cg_sense_single(y_demod, weight, sens, x0, n_iter=18, lam=1e-4):
    s = sens.astype(np.complex128)
    def A(x):
        return fft2c((x[:, :, None] * s).astype(np.complex64)).astype(np.complex128)
    def AH(k):
        return np.sum(ifft2c(k.astype(np.complex64)).astype(np.complex128) * s.conj(), axis=-1)

    b = AH(weight * y_demod)
    x = x0.astype(np.complex128).copy()
    r = b - (AH(weight * A(x)) + lam * x)
    p = r.copy()
    rsold = float(np.vdot(r, r).real)
    for _ in range(n_iter):
        if rsold < 1e-16:
            break
        Ap = AH(weight * A(p)) + lam * p
        pAp = float(np.vdot(p, Ap).real)
        if pAp <= 1e-18:
            break
        alpha = rsold / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        rsnew = float(np.vdot(r, r).real)
        p = r + (rsnew / max(rsold, 1e-30)) * p
        rsold = rsnew
    return x.astype(np.complex64)


class Prior:
    def __init__(self, scan):
        self.scan = scan

    def estimate(self, image, k, band, sigma, step, stage, correct):
        e = self.scan['echo']
        sh = self.scan['shared']
        # Run inverse-variance weighted per-echo CG-SENSE at periodic steps using current shot P and outlier mask
        if 'P' in sh and stage == 0 and (not correct) and step in (2, 6, 11, 16, 20, 23, 24):
            y = self.scan['y'].astype(np.complex128)
            shot = self.scan['shot']
            noise = self.scan['noise']
            sens = self.scan['sens']
            basis = sh['basis']
            p = sh['P'][e]
            active = shot >= 0
            ang = np.einsum('ij,ij->i', basis[active], p[shot[active]])
            y_dem = np.zeros_like(y)
            y_dem[active] = y[active] * np.exp(-1j * ang)[:, None]
            inlier = sh['inlier'][e]
            inv_v = 1.0 / (noise ** 2)
            wgt = inlier.astype(np.float64) * (inv_v / np.mean(inv_v))[None, None, :]
            n_it = 24 if step in (2, 6, 24) else 14
            sol = _cg_sense_single(y_dem, wgt, sens, image, n_iter=n_it, lam=5e-5)
            sh['sense_sol'][e] = sol
            return sol
        if 'sense_sol' in sh and e in sh['sense_sol'] and step >= 22:
            return sh['sense_sol'][e].copy()
        return np.asarray(image, dtype=np.complex64)
'''

    sake_body = b'''def _nav_init(train, basis):
    y = train['y'].astype(np.complex128)
    nav = train['nav'].astype(np.complex128)
    h, w = y.shape[1], y.shape[2]
    S = nav.shape[1]
    nr = slice(h // 2 - 2, h // 2 + 3)
    nc = slice(w // 2 - 2, w // 2 + 3)
    B = basis[nr, nc].reshape(-1, 3)
    ref = y[:, nr, nc, :]
    P = np.zeros((4, S, 3), dtype=np.float64)
    for s in range(1, S):
        z = np.sum(nav[:, s] * ref.conj(), axis=-1).reshape(4, 25)
        for e in range(4):
            ze = z[e]
            best_val, p = -1.0, np.zeros(3)
            for dr in (-1.5, -0.75, 0.0, 0.75, 1.5):
                for dc in (-1.5, -0.75, 0.0, 0.75, 1.5):
                    sc = np.sum(ze * np.exp(-1j * (B[:, 1] * dr + B[:, 2] * dc)))
                    if abs(sc) > best_val:
                        best_val = abs(sc)
                        p = np.array([np.clip(np.angle(sc), -1.5, 1.5), dr, dc])
            for _ in range(10):
                rv = ze * np.exp(-1j * (B @ p))
                g = np.imag(rv) @ B
                H = (B.T * np.maximum(np.real(rv), 0.0)) @ B + 1e-8 * np.eye(3)
                p = np.clip(p + np.linalg.solve(H, g), [-1.5, -2.0, -2.0], [1.5, 2.0, 2.0])
            P[e, s] = p
    return P


class Receiver:
    def __init__(self, scan, basis):
        self.scan = scan
        self.basis = basis
        sh = scan['shared']
        if 'P' not in sh:
            sh['basis'] = basis.astype(np.float64)
            sh['P'] = _nav_init(scan['train'], sh['basis'])
            sh['inlier'] = np.broadcast_to(scan['train']['shot'][:, :, :, None] >= 0, scan['train']['y'].shape).copy()
            sh['sense_sol'] = {}

    def update(self, gen, sigma, step, stage, correct):
        e = self.scan['echo']
        sh = self.scan['shared']
        y = self.scan['y'].astype(np.complex128)
        shot = self.scan['shot']
        noise = self.scan['noise']
        gen64 = gen.astype(np.complex128)
        p = sh['P'][e].copy()
        S = p.shape[0]

        # Per-echo robust Gauss-Newton peripheral shot refinement (no affine linking across echoes)
        if stage == 0 and (not correct) and step in (3, 7, 12, 17, 21, 23):
            inv_v = 1.0 / (noise ** 2)
            for s in range(1, S):
                m = (shot == s)
                if not np.any(m):
                    continue
                Bs = self.basis[m]
                ys = y[m]
                gs = gen64[m]
                for _ in range(4):
                    ang = Bs @ p[s]
                    mod = np.exp(1j * ang)[:, None]
                    z = np.abs(ys - gs * mod) / noise[None, :]
                    med = float(np.median(z)) + 1e-6
                    thr = max(4.2, 3.8 * med)
                    w_rob = np.where(z <= thr, 1.0, 0.0)
                    w_eff = w_rob * inv_v[None, :]
                    cross = np.sum(w_eff * (ys * np.conj(gs * mod)), axis=1)
                    grad = np.imag(cross) @ Bs
                    hess = (Bs.T * np.maximum(np.real(cross), 0.0)) @ Bs + 1e-8 * np.eye(3)
                    p[s] = np.clip(p[s] + np.linalg.solve(hess, grad), [-1.5, -2.0, -2.0], [1.5, 2.0, 2.0])
            sh['P'][e] = p

        # Adaptive outlier mask & robust gain
        active = shot >= 0
        ang = np.einsum('ij,ij->i', self.basis[active], p[shot[active]])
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
'''
    (out / "sampling.py").write_bytes(samp_pref + samp_body)
    (out / "SAKE.py").write_bytes(sake_pref + sake_body)
