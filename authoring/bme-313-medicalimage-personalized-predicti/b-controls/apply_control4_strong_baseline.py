"""Control 4: Strong competent classical baseline (exact PDE + exact blur + affine gain + 2-step rigid shift + fixed-power void heuristic, genuinely using all 4 upstream hooks)."""
import pathlib

WORKSPACE = pathlib.Path("/workspace")

GLIOMA_APPEND = '''
    def _build_ops(self):
        if getattr(self, "_ops_cache", None) is not None:
            return self._ops_cache
        d = self.dataset
        phi, P = d.phi, d.P
        inv_dx2 = 1.0 / 6.25
        self.param['rD'] = 1.0
        self.param['rRHO'] = 1.0
        gx_raw = np.minimum(phi[:-1, :, :], phi[1:, :, :]) * 0.5 * (P[:-1, :, :] + P[1:, :, :])
        gy_raw = np.minimum(phi[:, :-1, :], phi[:, 1:, :]) * 0.5 * (P[:, :-1, :] + P[:, 1:, :])
        gz_raw = np.minimum(phi[:, :, :-1], phi[:, :, 1:]) * 0.5 * (P[:, :, :-1] + P[:, :, 1:])
        zx, ox = np.zeros_like(gx_raw), np.ones_like(gx_raw)
        gx = self.pde3d(zx, zx, ox, ox, gx_raw * inv_dx2, zx, zx, ox, zx, zx, zx, zx, zx)['diffusion']
        zy, oy = np.zeros_like(gy_raw), np.ones_like(gy_raw)
        gy = self.pde3d(zy, zy, oy, oy, zy, gy_raw * inv_dx2, zy, zy, oy, zy, zy, zy, zy)['diffusion']
        zz, oz = np.zeros_like(gz_raw), np.ones_like(gz_raw)
        gz = self.pde3d(zz, zz, oz, oz, zz, zz, gz_raw * inv_dx2, zz, zz, oz, zz, zz, zz)['diffusion']
        prol_scale = self.pde3d(
            np.full((1,), 0.5), np.zeros((1,)), np.ones((1,)), np.ones((1,)),
            np.zeros((1,)), np.zeros((1,)), np.zeros((1,)),
            np.zeros((1,)), np.zeros((1,)), np.zeros((1,)),
            np.zeros((1,)), np.zeros((1,)), np.zeros((1,)),
        )['proliferation'][0] / 0.25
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
        """Competent 2-stage classical baseline:
        Stage 1: Fit PDE (D, R, c, th1, th2) using MRI fseg1loss/fseg2loss + exact PSF-blurred PET
                 with affine spatial gain (g0, gvec, bg) and fixed quadratic void (p=2), assuming delta=0.
        Stage 2: Estimate rigid PET shift delta via post-hoc correlation & re-fit cutoffs via fseg1loss/fseg2loss.
        Misses joint nonlinear coupling of (alpha, p, delta) with (D, R, c).
        """
        from scipy.optimize import minimize, minimize_scalar
        d = self.dataset
        phi, xyz, pet, valid, sigma = d.phi, d.xyz, d.pet, d.valid, float(d.sigma)
        gx, gy, gz, inv_phi, prol_scale = pde._build_ops()

        # Separable Gaussian kernel per CONTRACT.md
        r = int(np.floor(3.0 * sigma + 0.5))
        if r > 0 and sigma > 0.0:
            kk = np.arange(-r, r + 1, dtype=np.float64)
            gk = np.exp(-0.5 * (kk / sigma) ** 2)
            gk /= np.sum(gk)
        else:
            gk = np.array([1.0], dtype=np.float64)

        def blur3d(vol):
            if len(gk) == 1:
                return vol
            rad = len(gk) // 2
            out = vol
            for ax in range(3):
                pw = [(0, 0), (0, 0), (0, 0)]
                pw[ax] = (rad, rad)
                pad = np.pad(out, pw, mode="constant", constant_values=0.0)
                acc = np.zeros_like(out)
                n = out.shape[ax]
                for j, w in enumerate(gk):
                    sl = [slice(None), slice(None), slice(None)]
                    sl[ax] = slice(j, j + n)
                    acc += w * pad[tuple(sl)]
                out = acc
            return out

        def shift3d(vol, delta):
            nx, ny, nz = vol.shape
            res = vol
            for ax, (n, sh) in enumerate([(nx, delta[0]), (ny, delta[1]), (nz, delta[2])]):
                coords = np.arange(n, dtype=np.float64) - sh
                i0 = np.floor(coords).astype(np.int64)
                f = coords - i0
                i1 = i0 + 1
                w0 = np.where((i0 >= 0) & (i0 < n), 1.0 - f, 0.0)
                w1 = np.where((i1 >= 0) & (i1 < n), f, 0.0)
                i0c, i1c = np.clip(i0, 0, n - 1), np.clip(i1, 0, n - 1)
                if ax == 0:
                    res = w0[:, None, None] * res[i0c, :, :] + w1[:, None, None] * res[i1c, :, :]
                elif ax == 1:
                    res = w0[None, :, None] * res[:, i0c, :] + w1[None, :, None] * res[:, i1c, :]
                else:
                    res = w0[None, None, :] * res[:, :, i0c] + w1[None, None, :] * res[:, :, i1c]
            return res

        # Initial origin from core/flair centroid
        if np.any(d.core):
            c0 = np.mean(xyz[d.core], axis=0)
        elif np.any(d.flair):
            c0 = np.mean(xyz[d.flair], axis=0)
        else:
            c0 = np.zeros(3, dtype=np.float64)
        c0 = np.clip(c0, -11.5, 11.5)

        v_pos = valid & (pet > 0.0)
        v_all = valid
        xyz_pos = xyz[v_pos]
        y_pos = pet[v_pos]
        y_all = pet[v_all]
        xyz_all = xyz[v_all]

        def solve_affine_pet(sh_vol):
            # Linear least squares for (g0, gx, gy, gz, bg) on positive PET voxels
            if int(np.sum(v_pos)) < 8:
                return np.array([1.0, 0.0, 0.0, 0.0, 0.05])
            s = sh_vol[v_pos]
            A = np.column_stack([s, s * xyz_pos[:, 0], s * xyz_pos[:, 1], s * xyz_pos[:, 2], -np.ones_like(s)])
            # Ridge for stability
            AtA = A.T @ A + np.diag([1e-4, 1e-2, 1e-2, 1e-2, 1e-4])
            coef = np.linalg.solve(AtA, A.T @ y_pos)
            coef[0] = np.clip(coef[0], 0.75, 1.25)
            gnorm = np.linalg.norm(coef[1:4])
            if gnorm > 0.02:
                coef[1:4] *= 0.02 / gnorm
            coef[4] = np.clip(coef[4], 0.0, 0.22)
            return coef

        # Stage 1: Joint MRI (fseg1loss/fseg2loss) + blurred PET with fixed quadratic void (p=2) & delta=0
        def stage1_obj(z):
            D, R, cx, cy, cz, th1, th2, alpha = z
            u1 = pde._sim(D, R, np.array([cx, cy, cz]), steps=(40,))[40]
            w1 = phi * u1
            self.upredxdat = w1.reshape(-1, 1)
            self.param['th1'] = th1
            self.param['th2'] = th2
            l_mri = float(self.fseg1loss()) + float(self.fseg2loss())
            act = w1 * (1.0 - alpha * (w1 * w1))
            b_act = blur3d(act)
            coef = solve_affine_pet(b_act)
            pred = np.clip(
                (coef[0] + xyz_all @ coef[1:4]) * b_act[v_all] - coef[4],
                0.0, 1.0,
            )
            l_pet = float(np.mean((pred - y_all) ** 2))
            return l_mri + 6.0 * l_pet

        bnds1 = [
            (5.0, 19.0), (8.0, 14.0), (-12.0, 12.0), (-12.0, 12.0), (-12.0, 12.0),
            (0.2, 0.5), (0.5, 0.8), (0.0, 0.95),
        ]
        x1_0 = np.array([11.5, 11.0, c0[0], c0[1], c0[2], 0.35, 0.65, 0.35], dtype=np.float64)
        res1 = minimize(stage1_obj, x1_0, method="Powell", bounds=bnds1, options={"maxiter": 6, "ftol": 1e-4})
        z1 = np.clip(res1.x, [b[0] for b in bnds1], [b[1] for b in bnds1])

        # Stage 2: Estimate PET shift delta holding PDE fixed (classical 2-step registration),
        # then refine (D, R, c, th1, th2, alpha) with that fixed delta!
        u1_mid = pde._sim(z1[0], z1[1], z1[2:5], steps=(40,))[40]
        w1_mid = phi * u1_mid
        b_mid = blur3d(w1_mid * (1.0 - z1[7] * (w1_mid * w1_mid)))

        def shift_obj(delta):
            sh = shift3d(b_mid, delta)
            coef = solve_affine_pet(sh)
            pred = np.clip((coef[0] + xyz_all @ coef[1:4]) * sh[v_all] - coef[4], 0.0, 1.0)
            return float(np.mean((pred - y_all) ** 2))

        res_sh = minimize(shift_obj, np.zeros(3), method="Nelder-Mead", options={"maxiter": 40, "xatol": 0.02})
        delta_hat = np.clip(res_sh.x, -0.78, 0.78)

        def stage2_obj(z):
            D, R, cx, cy, cz, th1, th2, alpha = z
            u1 = pde._sim(D, R, np.array([cx, cy, cz]), steps=(40,))[40]
            w1 = phi * u1
            self.upredxdat = w1.reshape(-1, 1)
            self.param['th1'] = th1
            self.param['th2'] = th2
            l_mri = float(self.fseg1loss()) + float(self.fseg2loss())
            sh = shift3d(blur3d(w1 * (1.0 - alpha * (w1 * w1))), delta_hat)
            coef = solve_affine_pet(sh)
            pred = np.clip((coef[0] + xyz_all @ coef[1:4]) * sh[v_all] - coef[4], 0.0, 1.0)
            l_pet = float(np.mean((pred - y_all) ** 2))
            return l_mri + 6.0 * l_pet

        res2 = minimize(stage2_obj, z1, method="L-BFGS-B", bounds=bnds1, options={"maxiter": 20, "ftol": 1e-7})
        z2 = np.clip(res2.x, [b[0] for b in bnds1], [b[1] for b in bnds1])

        # Final 1D cutoff polish directly via fseg1loss / fseg2loss
        u1_fin = pde._sim(z2[0], z2[1], z2[2:5], steps=(40,))[40]
        self.upredxdat = (phi * u1_fin).reshape(-1, 1)
        def f1(t):
            self.param['th1'] = float(t)
            return float(self.fseg1loss())
        def f2(t):
            self.param['th2'] = float(t)
            return float(self.fseg2loss())
        th1_fin = float(minimize_scalar(f1, bounds=(0.2, 0.5), method="bounded").x)
        th2_fin = float(minimize_scalar(f2, bounds=(0.5, 0.8), method="bounded").x)
        return np.array([z2[0], z2[1], z2[2], z2[3], z2[4], th1_fin, th2_fin], dtype=np.float64)
'''

def patch(path, append_code):
    text = path.read_text(encoding="utf-8")
    marker = "    # Extension point"
    idx = text.index(marker) + len(marker)
    path.write_text(text[:idx] + "\n" + append_code.lstrip("\n"), encoding="utf-8")

patch(WORKSPACE / "glioma.py", GLIOMA_APPEND)
patch(WORKSPACE / "losses.py", LOSSES_APPEND)
print("Applied Control 4 (strong-competent-baseline)")
