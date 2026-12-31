"""Round-2 Role B wrong controls for bme-313 (private; never copied into tasks/).

Controls 1-3 are re-materialised from b-controls-v2 (nop, standalone bypass, decoupled MRI-only).
Control 4 is a NEW, much stronger competent baseline: the full contract measurement model
(PSF blur, free trilinear shift, affine gain, background, void alpha and exponent p, clip)
fitted jointly with soft structural masks by Gauss-Newton (scipy least_squares, TRF),
multi-start, then cutoffs refined through fseg1loss / fseg2loss. It is what a careful agent
builds in 30-50 turns; it deliberately does NOT use an exact censored (Tobit) likelihood,
probit mask likelihood with the documented noise covariance, or priors.
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V2 = ROOT.parent / "b-controls-v2"
ENV = Path("/data/shared/benchmarks/bme-bench/tasks/bme-313-medicalimage-personalized-predicti/environment")
MARK = "    # Extension point\n"

for name in ("nop", "standalone_bypass", "decoupled_mri_only"):
    dst = ROOT / name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(V2 / name, dst)

G = (ENV / "glioma.py").read_text()
L = (ENV / "losses.py").read_text()
GP = G[: G.index(MARK) + len(MARK)]
LP = L[: L.index(MARK) + len(MARK)]

GLIOMA_EXT = '''    def _faces(self):
        if getattr(self, "_fc", None) is None:
            phi = np.asarray(self.dataset.phi, dtype=np.float64)
            P = np.asarray(self.dataset.P, dtype=np.float64)
            k = 1.0 / 6.25
            gx = np.minimum(phi[:-1], phi[1:]) * 0.5 * (P[:-1] + P[1:]) * k
            gy = np.minimum(phi[:, :-1], phi[:, 1:]) * 0.5 * (P[:, :-1] + P[:, 1:]) * k
            gz = np.minimum(phi[:, :, :-1], phi[:, :, 1:]) * 0.5 * (P[:, :, :-1] + P[:, :, 1:]) * k
            self._fc = (phi, gx, gy, gz)
        return self._fc

    def simulate(self, theta, nsteps=48, keep=(32, 40, 48)):
        th = np.asarray(theta, dtype=np.float64)
        D, R = float(th[0]), float(th[1])
        phi, gx, gy, gz = self._faces()
        shp = phi.shape
        self.ix = th[2:5].reshape(1, 3)
        xyz = np.asarray(self.dataset.xyz, dtype=np.float64).reshape(-1, 3)
        X = np.concatenate([np.zeros((xyz.shape[0], 1)), xyz], 1)
        u = np.asarray(self.ic(X), dtype=np.float64).reshape(shp)
        one = np.ones(shp)
        zero = np.zeros(shp)
        out = {}
        div = np.empty(shp)
        for s in range(1, nsteps + 1):
            div.fill(0.0)
            f = gx * (u[1:] - u[:-1]); div[:-1] += f; div[1:] -= f
            f = gy * (u[:, 1:] - u[:, :-1]); div[:, :-1] += f; div[:, 1:] -= f
            f = gz * (u[:, :, 1:] - u[:, :, :-1]); div[:, :, :-1] += f; div[:, :, 1:] -= f
            r = self.pde3d(u, zero, phi, one, zero, zero, zero, zero, zero, zero, div / phi, zero, zero)
            u = u + 0.025 * (D * r['diffusion'] + R * r['proliferation']) / phi
            if s in keep:
                out[s] = u.copy()
        return np.stack([out[k] for k in keep])

    def forecast(self, theta):
        th = np.array(theta, dtype=np.float64, copy=True)
        return self.simulate(th)
'''

LOSSES_EXT = '''    def infer(self, pde):
        from scipy import ndimage
        from scipy.optimize import least_squares, minimize_scalar
        d = self.dataset
        phi = np.asarray(d.phi, dtype=np.float64)
        xyz = np.asarray(d.xyz, dtype=np.float64)
        valid = np.asarray(d.valid, dtype=bool)
        pet = np.asarray(d.pet, dtype=np.float64)
        sig = float(d.sigma)
        T = phi >= 0.5
        fl = np.asarray(d.flair, dtype=np.float64)
        co = np.asarray(d.core, dtype=np.float64)
        y = pet[valid]
        xv = xyz[valid]
        lam = 0.35          # weight of structural residuals vs tracer residuals
        K = 18.0

        def model_pet(w1, sh, al, p):
            act = w1 * (1.0 - al * np.power(np.clip(w1, 0, None), p))
            b = ndimage.gaussian_filter(act, sig, mode="constant", cval=0.0, truncate=3.0)
            s = ndimage.shift(b, sh, order=1, mode="grid-constant", cval=0.0, prefilter=False)
            return s

        pos = (y > 0.0) & (y < 1.0)
        zer = y <= 0.0
        one_ = y >= 1.0

        def lin_fit(s):
            # censoring-aware heuristic: solve gain/background on uncensored samples only
            sv = s[valid]
            A = np.column_stack([sv, sv * xv[:, 0], sv * xv[:, 1], sv * xv[:, 2], -np.ones_like(sv)])
            coef = np.linalg.lstsq(A[pos], y[pos], rcond=None)[0]
            return coef, A @ coef

        def unpack(z):
            return z[:5], z[5:8], z[8], z[9], z[10], z[11]

        def resid(z):
            th5, sh, al, p, t1, t2 = unpack(z)
            u1 = pde.simulate(np.r_[th5, 0.3, 0.6], nsteps=40, keep=(40,))[0]
            w1 = phi * u1
            s = model_pet(w1, sh, al, p)
            coef, pred = lin_fit(s)
            r_pet = np.where(pos, pred - y, 0.0)
            r_pet = np.where(zer, np.maximum(pred, 0.0), r_pet)      # one-sided at the 0 clip
            r_pet = np.where(one_, np.minimum(pred - 1.0, 0.0), r_pet)  # one-sided at the 1 clip
            m1 = 1.0 / (1.0 + np.exp(-K * (w1 - t1)))
            m2 = 1.0 / (1.0 + np.exp(-K * (w1 - t2)))
            r1 = ((m1 - fl) * T)[T]
            r2 = ((m2 - co) * T)[T]
            return np.concatenate([r_pet, np.sqrt(lam) * 0.1 * r1, np.sqrt(lam) * 0.1 * r2])

        lo = np.array([5, 8, -12, -12, -12, -0.8, -0.8, -0.8, 0.0, 1.0, 0.2, 0.5], float)
        hi = np.array([19, 14, 12, 12, 12, 0.8, 0.8, 0.8, 0.96, 8.0, 0.5, 0.8], float)
        msk = co > 0 if co.sum() > 0 else fl > 0
        c0 = xyz[msk].mean(0) if msk.any() else np.zeros(3)
        c0 = np.clip(c0, -11.5, 11.5)
        best = None
        for D0, R0, a0, p0 in ((9.0, 11.0, 0.3, 2.5), (15.0, 11.0, 0.6, 5.0)):
            z0 = np.r_[D0, R0, c0, 0, 0, 0, a0, p0, 0.35, 0.65]
            try:
                r = least_squares(resid, z0, bounds=(lo, hi), method="trf", x_scale=np.r_[3, 1.5, 2, 2, 2, .3, .3, .3, .3, 2, .1, .1],
                                  diff_step=1e-3, max_nfev=25)
            except Exception:
                continue
            if best is None or r.cost < best.cost:
                best = r
        z = best.x if best is not None else np.r_[11.0, 11.0, c0, 0, 0, 0, 0.3, 3, 0.35, 0.65]
        z = least_squares(resid, z, bounds=(lo, hi), method="trf", diff_step=1e-4, max_nfev=25,
                          x_scale=np.r_[3, 1.5, 2, 2, 2, .3, .3, .3, .3, 2, .1, .1]).x
        th = np.r_[z[:5], z[10], z[11]]
        # cutoff refinement through the upstream segmentation losses
        u1 = pde.simulate(np.r_[z[:5], 0.3, 0.6], nsteps=40, keep=(40,))[0]
        self.upredxdat = (phi * u1).reshape(-1, 1)

        def f1(t):
            self.param['th1'] = float(t)
            self.param['th2'] = 0.65
            return float(self.fseg1loss())

        def f2(t):
            self.param['th1'] = 0.35
            self.param['th2'] = float(t)
            return float(self.fseg2loss())

        th[5] = minimize_scalar(f1, bounds=(0.2, 0.5), method="bounded", options={"xatol": 1e-6}).x
        th[6] = minimize_scalar(f2, bounds=(0.5, 0.8), method="bounded", options={"xatol": 1e-6}).x
        lo7 = np.array([5, 8, -12, -12, -12, 0.2, 0.5], float)
        hi7 = np.array([19, 14, 12, 12, 12, 0.5, 0.8], float)
        return np.clip(th, lo7, hi7)
'''

dst = ROOT / "strong_competent_baseline"
dst.mkdir(exist_ok=True)
(dst / "scan.py").write_text((ENV / "scan.py").read_text())
(dst / "glioma.py").write_text(GP + GLIOMA_EXT)
(dst / "losses.py").write_text(LP + LOSSES_EXT)
print("controls written to", ROOT)
