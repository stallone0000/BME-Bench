"""Control 3: Decoupled naive linear-PET + MRI solver genuinely using all 4 upstream hooks."""
import pathlib

WORKSPACE = pathlib.Path("/workspace")

GLIOMA_APPEND = '''
    def _build_ops(self):
        if getattr(self, "_ops_cache", None) is not None:
            return self._ops_cache
        d = self.dataset
        phi, P = d.phi, d.P
        inv_dx2 = 1.0 / 6.25
        # Use pde3d with unit gradients/second-derivatives to assemble face conductances
        # Face flux: min(phi_i, phi_j) * 0.5*(P_i + P_j) / 2.5^2
        z = np.zeros_like(phi)
        self.param['rD'] = 1.0
        self.param['rRHO'] = 1.0
        gx_raw = np.minimum(phi[:-1, :, :], phi[1:, :, :]) * 0.5 * (P[:-1, :, :] + P[1:, :, :])
        gy_raw = np.minimum(phi[:, :-1, :], phi[:, 1:, :]) * 0.5 * (P[:, :-1, :] + P[:, 1:, :])
        gz_raw = np.minimum(phi[:, :, :-1], phi[:, :, 1:]) * 0.5 * (P[:, :, :-1] + P[:, :, 1:])
        zx = np.zeros_like(gx_raw)
        ox = np.ones_like(gx_raw)
        gx = self.pde3d(zx, zx, ox, ox, gx_raw * inv_dx2, zx, zx, ox, zx, zx, zx, zx, zx)['diffusion']
        zy = np.zeros_like(gy_raw)
        oy = np.ones_like(gy_raw)
        gy = self.pde3d(zy, zy, oy, oy, zy, gy_raw * inv_dx2, zy, zy, oy, zy, zy, zy, zy)['diffusion']
        zz = np.zeros_like(gz_raw)
        oz = np.ones_like(gz_raw)
        gz = self.pde3d(zz, zz, oz, oz, zz, zz, gz_raw * inv_dx2, zz, zz, oz, zz, zz, zz)['diffusion']
        # Proliferation factor from pde3d
        prol_scale = self.pde3d(np.full((1,), 0.5), np.zeros((1,)), np.ones((1,)), np.ones((1,)),
                                np.zeros((1,)), np.zeros((1,)), np.zeros((1,)),
                                np.zeros((1,)), np.zeros((1,)), np.zeros((1,)),
                                np.zeros((1,)), np.zeros((1,)), np.zeros((1,)))['proliferation'][0] / 0.25
        self._ops_cache = (gx, gy, gz, 1.0 / phi, float(prol_scale))
        return self._ops_cache

    def _sim(self, D, R, c, steps=(32, 40, 48)):
        d = self.dataset
        gx, gy, gz, inv_phi, prol_scale = self._build_ops()
        self.ix = np.asarray(c, dtype=np.float64)
        coords = d.xyz.reshape(-1, 3)
        x4 = np.concatenate([np.zeros((coords.shape[0], 1), dtype=np.float64), coords], axis=1)
        u = self.ic(x4).reshape(d.phi.shape)
        max_step = max(steps)
        out = {}
        for step in range(1, max_step + 1):
            flux = np.zeros_like(u)
            fx = gx * (u[1:, :, :] - u[:-1, :, :])
            flux[:-1, :, :] += fx
            flux[1:, :, :] -= fx
            fy = gy * (u[:, 1:, :] - u[:, :-1, :])
            flux[:, :-1, :] += fy
            flux[:, 1:, :] -= fy
            fz = gz * (u[:, :, 1:] - u[:, :, :-1])
            flux[:, :, :-1] += fz
            flux[:, :, 1:] -= fz
            u = u + 0.025 * ((D * inv_phi * flux) + (R * prol_scale) * u * (1.0 - u))
            if step in steps:
                out[step] = u.copy()
        return out

    def forecast(self, theta):
        theta = np.asarray(theta, dtype=np.float64)
        out = self._sim(float(theta[0]), float(theta[1]), theta[2:5], steps=(32, 40, 48))
        return np.stack([out[32], out[40], out[48]], axis=0)
'''

LOSSES_APPEND = '''
    def infer(self, pde):
        from scipy.optimize import minimize
        d = self.dataset
        # Initial center from core/flair centroid
        if np.any(d.core):
            c0 = np.mean(d.xyz[d.core], axis=0)
        elif np.any(d.flair):
            c0 = np.mean(d.xyz[d.flair], axis=0)
        else:
            c0 = np.zeros(3, dtype=np.float64)
        c0 = np.clip(c0, -11.5, 11.5)

        pet_mask = d.valid & (d.pet > 0.0)
        pet_obs = d.pet[pet_mask]

        def obj(x):
            D, R, cx, cy, cz, th1, th2 = x
            u1 = pde._sim(D, R, np.array([cx, cy, cz]), steps=(40,))[40]
            w1 = d.phi * u1
            self.upredxdat = w1.reshape(-1, 1)
            self.param['th1'] = th1
            self.param['th2'] = th2
            l1 = float(self.fseg1loss())
            l2 = float(self.fseg2loss())
            # Naive linear scalar PET model (ignores void, blur, shift, affine gain)
            if np.any(pet_mask):
                w_p = w1[pet_mask]
                A = np.column_stack([w_p, -np.ones_like(w_p)])
                coef, _, _, _ = np.linalg.lstsq(A, pet_obs, rcond=None)
                m_lin = float(np.clip(coef[0], 0.5, 1.5))
                bg_lin = float(np.clip(coef[1], 0.0, 0.25))
                self.param['m'] = m_lin
                self.param['A'] = bg_lin
                pred = np.clip(m_lin * w_p - bg_lin, 0.0, 1.0)
                l_pet = float(np.mean((pred - pet_obs) ** 2))
            else:
                l_pet = 0.0
            return l1 + l2 + 2.0 * l_pet

        x0 = np.array([11.5, 11.0, c0[0], c0[1], c0[2], 0.35, 0.65], dtype=np.float64)
        bounds = [(5.0, 19.0), (8.0, 14.0), (-12.0, 12.0), (-12.0, 12.0), (-12.0, 12.0), (0.2, 0.5), (0.5, 0.8)]
        res = minimize(obj, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 25, "ftol": 1e-6})
        th = np.clip(res.x, [b[0] for b in bounds], [b[1] for b in bounds])
        return th.astype(np.float64)
'''

def patch(path, append_code):
    text = path.read_text(encoding="utf-8")
    marker = "    # Extension point"
    idx = text.index(marker) + len(marker)
    path.write_text(text[:idx] + "\n" + append_code.lstrip("\n"), encoding="utf-8")

patch(WORKSPACE / "glioma.py", GLIOMA_APPEND)
patch(WORKSPACE / "losses.py", LOSSES_APPEND)
print("Applied Control 3 (decoupled-naive)")
