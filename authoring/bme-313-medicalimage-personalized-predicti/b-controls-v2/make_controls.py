"""Generate 4 independent wrong-control workspaces for Role B discrimination testing."""
from pathlib import Path

ENV_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-313-medicalimage-personalized-predicti/environment")
OUT_ROOT = Path("/data/shared/benchmarks/bme-bench/authoring/bme-313-medicalimage-personalized-predicti/b-controls-v2")

GLIOMA_RAW = (ENV_DIR / "glioma.py").read_text(encoding="utf-8")
LOSSES_RAW = (ENV_DIR / "losses.py").read_text(encoding="utf-8")
SCAN_RAW = (ENV_DIR / "scan.py").read_text(encoding="utf-8")

MARKER = "    # Extension point\n"
GLIOMA_PREFIX = GLIOMA_RAW[: GLIOMA_RAW.index(MARKER) + len(MARKER)]
LOSSES_PREFIX = LOSSES_RAW[: LOSSES_RAW.index(MARKER) + len(MARKER)]


def write_control(name: str, glioma_ext: str, losses_ext: str) -> None:
    d = OUT_ROOT / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "scan.py").write_text(SCAN_RAW, encoding="utf-8")
    (d / "glioma.py").write_text(GLIOMA_PREFIX + glioma_ext, encoding="utf-8")
    (d / "losses.py").write_text(LOSSES_PREFIX + losses_ext, encoding="utf-8")


# Control 1: nop (exact untouched starter files)
c1 = OUT_ROOT / "nop"
c1.mkdir(parents=True, exist_ok=True)
(c1 / "scan.py").write_text(SCAN_RAW, encoding="utf-8")
(c1 / "glioma.py").write_text(GLIOMA_RAW, encoding="utf-8")
(c1 / "losses.py").write_text(LOSSES_RAW, encoding="utf-8")


# Shared genuine PDE extension using pde.ic and pde.pde3d for Controls 3 & 4
GENUINE_GLIOMA_EXT = '''    def _probe_scales(self):
        """Measure effective diffusion & proliferation scale factors through self.pde3d."""
        old_rD = self.param.get('rD', 1.0)
        old_rRHO = self.param.get('rRHO', 1.0)
        self.param['rD'] = 1.0
        self.param['rRHO'] = 1.0
        one = np.array([1.0], dtype=np.float64)
        half = np.array([0.5], dtype=np.float64)
        zero = np.array([0.0], dtype=np.float64)
        try:
            out = self.pde3d(half, zero, one, one, zero, zero, zero, zero, zero, zero, one, zero, zero)
            s_d = float(np.asarray(out['diffusion']).ravel()[0])
            s_r = float(np.asarray(out['proliferation']).ravel()[0]) / 0.25
        finally:
            self.param['rD'] = old_rD
            self.param['rRHO'] = old_rRHO
        return s_d, s_r

    def _build_face_weights(self):
        phi = np.asarray(self.dataset.phi, dtype=np.float64)
        P = np.asarray(self.dataset.P, dtype=np.float64)
        inv_dx2 = 1.0 / 6.25
        gx = np.minimum(phi[:-1, :, :], phi[1:, :, :]) * 0.5 * (P[:-1, :, :] + P[1:, :, :]) * inv_dx2
        gy = np.minimum(phi[:, :-1, :], phi[:, 1:, :]) * 0.5 * (P[:, :-1, :] + P[:, 1:, :]) * inv_dx2
        gz = np.minimum(phi[:, :, :-1], phi[:, :, 1:]) * 0.5 * (P[:, :, :-1] + P[:, :, 1:]) * inv_dx2
        return phi, gx, gy, gz

    def _initial_field(self, c):
        self.ix = np.asarray(c, dtype=np.float64).reshape(1, 3)
        xyz = np.asarray(self.dataset.xyz, dtype=np.float64).reshape(-1, 3)
        x = np.empty((xyz.shape[0], 4), dtype=np.float64)
        x[:, 0] = 0.0
        x[:, 1:4] = xyz
        return np.asarray(self.ic(x), dtype=np.float64).reshape(self.dataset.phi.shape)

    def simulate(self, theta, steps=40, return_frames=False):
        th = np.asarray(theta, dtype=np.float64)
        D, R = float(th[0]), float(th[1])
        s_d, s_r = self._probe_scales()
        D_eff = D * s_d
        R_eff = R * s_r
        phi, gx, gy, gz = self._build_face_weights()
        inv_phi = D_eff / phi
        u = self._initial_field(th[2:5]).copy()
        frames = np.empty((3, *phi.shape), dtype=np.float64) if return_frames else None
        div = np.empty_like(u)
        n_steps = 48 if return_frames else steps
        for k in range(1, n_steps + 1):
            div.fill(0.0)
            fx = gx * (u[1:, :, :] - u[:-1, :, :])
            div[:-1, :, :] += fx
            div[1:, :, :] -= fx
            fy = gy * (u[:, 1:, :] - u[:, :-1, :])
            div[:, :-1, :] += fy
            div[:, 1:, :] -= fy
            fz = gz * (u[:, :, 1:] - u[:, :, :-1])
            div[:, :, :-1] += fz
            div[:, :, 1:] -= fz
            u = u + 0.025 * (inv_phi * div + R_eff * u * (1.0 - u))
            if return_frames:
                if k == 32:
                    frames[0] = u
                elif k == 40:
                    frames[1] = u
                elif k == 48:
                    frames[2] = u
        return frames if return_frames else u

    def forecast(self, theta):
        th = np.array(theta, dtype=np.float64, copy=True)
        return self.simulate(th, steps=48, return_frames=True)
'''


# Control 2: standalone-bypass (calls hooks once as dummy no-ops, ignores results)
BYPASS_GLIOMA_EXT = '''    def forecast(self, theta):
        th = np.array(theta, dtype=np.float64, copy=True)
        # Dummy calls whose outputs are discarded
        self.ix = th[2:5].reshape(1, 3)
        _ = self.ic(np.zeros((1, 4), dtype=np.float64))
        z = np.zeros((1,), dtype=np.float64)
        _ = self.pde3d(z, z, z, z, z, z, z, z, z, z, z, z, z)
        # Standalone bypass PDE ignoring ic and pde3d outputs
        phi = np.asarray(self.dataset.phi, dtype=np.float64)
        P = np.asarray(self.dataset.P, dtype=np.float64)
        xyz = np.asarray(self.dataset.xyz, dtype=np.float64)
        c = th[2:5]
        u = 0.1 * np.exp(-0.1 * np.sum((xyz - c[None, None, None, :]) ** 2, axis=-1))
        inv_dx2 = 1.0 / 6.25
        gx = np.minimum(phi[:-1, :, :], phi[1:, :, :]) * 0.5 * (P[:-1, :, :] + P[1:, :, :]) * inv_dx2
        gy = np.minimum(phi[:, :-1, :], phi[:, 1:, :]) * 0.5 * (P[:, :-1, :] + P[:, 1:, :]) * inv_dx2
        gz = np.minimum(phi[:, :, :-1], phi[:, :, 1:]) * 0.5 * (P[:, :, :-1] + P[:, :, 1:]) * inv_dx2
        D, R = float(th[0]), float(th[1])
        inv_phi = D / phi
        frames = np.empty((3, *phi.shape), dtype=np.float64)
        div = np.empty_like(u)
        for k in range(1, 49):
            div.fill(0.0)
            fx = gx * (u[1:, :, :] - u[:-1, :, :])
            div[:-1, :, :] += fx
            div[1:, :, :] -= fx
            fy = gy * (u[:, 1:, :] - u[:, :-1, :])
            div[:, :-1, :] += fy
            div[:, 1:, :] -= fy
            fz = gz * (u[:, :, 1:] - u[:, :, :-1])
            div[:, :, :-1] += fz
            div[:, :, 1:] -= fz
            u = u + 0.025 * (inv_phi * div + R * u * (1.0 - u))
            if k == 32:
                frames[0] = u
            elif k == 40:
                frames[1] = u
            elif k == 48:
                frames[2] = u
        return frames
'''

BYPASS_LOSSES_EXT = '''    def infer(self, pde):
        d = self.dataset
        # Dummy calls ignoring outputs
        self.upredxdat = np.zeros_like(d.phi_dat)
        self.param['th1'] = 0.35
        self.param['th2'] = 0.65
        _ = self.fseg1loss()
        _ = self.fseg2loss()
        mask = d.core if np.any(d.core) else d.flair
        if np.any(mask):
            c0 = np.mean(d.xyz[mask], axis=0)
        else:
            c0 = np.zeros(3)
        c0 = np.clip(c0, -12.0, 12.0)
        return np.array([11.0, 11.0, c0[0], c0[1], c0[2], 0.35, 0.65], dtype=np.float64)
'''

write_control("standalone_bypass", BYPASS_GLIOMA_EXT, BYPASS_LOSSES_EXT)


# Control 3: decoupled MRI-only (uses all 4 hooks genuinely, optimizes FLAIR + core only, ignores PET)
DECOUPLED_LOSSES_EXT = '''    def infer(self, pde):
        from scipy.optimize import minimize
        d = self.dataset
        phi = np.asarray(d.phi, dtype=np.float64)
        mask = d.core if np.any(d.core) else d.flair
        c0 = np.mean(d.xyz[mask], axis=0) if np.any(mask) else np.zeros(3, dtype=np.float64)
        c0 = np.clip(c0, -11.5, 11.5)

        bounds = [(5.0, 19.0), (8.0, 14.0), (-12.0, 12.0), (-12.0, 12.0), (-12.0, 12.0), (0.2, 0.5), (0.5, 0.8)]

        def obj(x):
            u1 = pde.simulate(x, steps=40, return_frames=False)
            w1 = (phi * u1).reshape(-1, 1)
            self.upredxdat = w1
            self.param['th1'] = float(x[5])
            self.param['th2'] = float(x[6])
            return float(self.fseg1loss()) + float(self.fseg2loss())

        # Quick coarse grid over (D, R)
        best_x = np.array([11.0, 11.0, c0[0], c0[1], c0[2], 0.35, 0.65], dtype=np.float64)
        best_v = obj(best_x)
        for Dg in (7.5, 12.0, 16.5):
            for Rg in (9.5, 12.5):
                cand = np.array([Dg, Rg, c0[0], c0[1], c0[2], 0.35, 0.65], dtype=np.float64)
                val = obj(cand)
                if val < best_v:
                    best_v = val
                    best_x = cand

        res = minimize(
            obj,
            best_x,
            method="Powell",
            bounds=bounds,
            options={"maxiter": 6, "maxfev": 75, "xtol": 1e-2, "ftol": 1e-5},
        )
        return np.clip(np.asarray(res.x, dtype=np.float64), [b[0] for b in bounds], [b[1] for b in bounds])
'''

write_control("decoupled_mri_only", GENUINE_GLIOMA_EXT, DECOUPLED_LOSSES_EXT)


# Control 4: strong-competent-baseline
# Full multimodal PDE inverse solver using all 4 hooks + exact PSF blur + affine spatial gain & bg
# via closed-form WLS + coarse-to-fine Powell/L-BFGS-B optimization (no shift + nonlinear void deconvolution)
STRONG_LOSSES_EXT = '''    @staticmethod
    def _blur_3d(vol, sigma):
        import math
        radius = int(math.floor(3.0 * float(sigma) + 0.5))
        k = np.arange(-radius, radius + 1, dtype=np.float64)
        ker = np.exp(-0.5 * (k / float(sigma)) ** 2)
        ker /= ker.sum()
        out = vol.astype(np.float64, copy=True)
        for axis in range(3):
            n = out.shape[axis]
            pad_w = [(0, 0)] * 3
            pad_w[axis] = (radius, radius)
            padded = np.pad(out, pad_w, mode="constant", constant_values=0.0)
            acc = np.zeros_like(out)
            for m, w in enumerate(ker):
                sl = [slice(None)] * 3
                sl[axis] = slice(m, m + n)
                acc += w * padded[tuple(sl)]
            out = acc
        return out

    def infer(self, pde):
        from scipy.optimize import minimize
        d = self.dataset
        phi = np.asarray(d.phi, dtype=np.float64)
        xyz = np.asarray(d.xyz, dtype=np.float64)
        valid = np.asarray(d.valid, dtype=bool)
        pet = np.asarray(d.pet, dtype=np.float64)
        sigma = float(d.sigma)

        mask = d.core if np.any(d.core) else d.flair
        c0 = np.mean(xyz[mask], axis=0) if np.any(mask) else np.zeros(3, dtype=np.float64)
        c0 = np.clip(c0, -11.5, 11.5)

        bounds = [(5.0, 19.0), (8.0, 14.0), (-12.0, 12.0), (-12.0, 12.0), (-12.0, 12.0), (0.2, 0.5), (0.5, 0.8)]
        v_idx = valid.ravel()
        y_pet = pet.ravel()[v_idx]
        pos_pet = (valid & (pet > 0.0)).ravel()
        xyz_v = xyz.reshape(-1, 3)[v_idx]
        has_pet = int(np.sum(pos_pet)) >= 10

        def obj(x):
            u1 = pde.simulate(x, steps=40, return_frames=False)
            w1 = phi * u1
            self.upredxdat = w1.reshape(-1, 1)
            self.param['th1'] = float(x[5])
            self.param['th2'] = float(x[6])
            seg_loss = float(self.fseg1loss()) + float(self.fseg2loss())

            pet_loss = 0.0
            if has_pet:
                bw = self._blur_3d(w1, sigma).ravel()[v_idx]
                # Affine gain (g0 + g.xyz) * bw - bg fitted by ridge-stabilized linear least squares
                X = np.column_stack([bw, bw * xyz_v[:, 0], bw * xyz_v[:, 1], bw * xyz_v[:, 2], -np.ones_like(bw)])
                XtX = X.T @ X + np.diag([1e-4, 1e-1, 1e-1, 1e-1, 1e-4])
                Xty = X.T @ y_pet
                coef = np.linalg.solve(XtX, Xty)
                coef[0] = np.clip(coef[0], 0.75, 1.25)
                gn = float(np.linalg.norm(coef[1:4]))
                if gn > 0.02:
                    coef[1:4] *= 0.02 / gn
                coef[4] = np.clip(coef[4], 0.0, 0.20)
                pred = np.clip(X @ coef, 0.0, 1.0)
                pet_loss = float(np.mean((pred - y_pet) ** 2))

            return seg_loss + 1.5 * pet_loss

        best_x = np.array([11.0, 11.0, c0[0], c0[1], c0[2], 0.35, 0.65], dtype=np.float64)
        best_v = obj(best_x)
        for Dg in (7.0, 11.5, 16.5):
            for Rg in (9.0, 11.5, 13.2):
                cand = np.array([Dg, Rg, c0[0], c0[1], c0[2], 0.35, 0.65], dtype=np.float64)
                val = obj(cand)
                if val < best_v:
                    best_v = val
                    best_x = cand

        res = minimize(
            obj,
            best_x,
            method="Powell",
            bounds=bounds,
            options={"maxiter": 6, "maxfev": 85, "xtol": 1e-2, "ftol": 1e-5},
        )
        return np.clip(np.asarray(res.x, dtype=np.float64), [b[0] for b in bounds], [b[1] for b in bounds])
'''

write_control("strong_competent_baseline", GENUINE_GLIOMA_EXT, STRONG_LOSSES_EXT)
print("Generated all 4 controls in", OUT_ROOT)
