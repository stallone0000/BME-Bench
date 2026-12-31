"""Control 4: Strong competent classical baseline (Numba-accelerated exact PDE via pde.ic/pde.pde3d, exact PSF blur, affine gain, 2-step rigid shift + fixed quadratic void p=2, genuine fseg1loss/fseg2loss)."""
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
        coords = d.xyz.reshape(-1, 3)
        x4 = np.concatenate([np.zeros((coords.shape[0], 1), dtype=np.float64), coords], axis=1)
        self._ops_cache = (gx, gy, gz, 1.0 / phi, float(prol_scale), x4)
        return self._ops_cache

    def _sim(self, D, R, c, full=False):
        d = self.dataset
        gx, gy, gz, inv_phi, prol_scale, x4 = self._build_ops()
        self.ix = np.asarray(c, dtype=np.float64)
        u0 = self.ic(x4).reshape(d.phi.shape)
        return _step_numba(u0, gx, gy, gz, inv_phi, float(D), float(R * prol_scale), full)

    def forecast(self, theta):
        theta = np.asarray(theta, dtype=np.float64)
        return self._sim(float(theta[0]), float(theta[1]), theta[2:5], full=True)


from numba import njit


@njit
def _step_numba(u0, gx, gy, gz, inv_phi, D, R_eff, full):
    nx, ny, nz = u0.shape
    u = u0.copy()
    un = np.empty_like(u)
    nsteps = 48 if full else 40
    out = np.empty((3 if full else 1, nx, ny, nz))
    for step in range(1, nsteps + 1):
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    v = u[i, j, k]
                    fl = 0.0
                    if i > 0:
                        fl += gx[i - 1, j, k] * (u[i - 1, j, k] - v)
                    if i + 1 < nx:
                        fl += gx[i, j, k] * (u[i + 1, j, k] - v)
                    if j > 0:
                        fl += gy[i, j - 1, k] * (u[i, j - 1, k] - v)
                    if j + 1 < ny:
                        fl += gy[i, j, k] * (u[i, j + 1, k] - v)
                    if k > 0:
                        fl += gz[i, j, k - 1] * (u[i, j, k - 1] - v)
                    if k + 1 < nz:
                        fl += gz[i, j, k] * (u[i, j, k + 1] - v)
                    un[i, j, k] = v + 0.025 * (D * inv_phi[i, j, k] * fl + R_eff * v * (1.0 - v))
        u, un = un, u
        if full and (step == 32 or step == 40 or step == 48):
            out[(step - 32) // 8] = u
    if not full:
        out[0] = u
    return out
'''

LOSSES_APPEND = '''
    def infer(self, pde):
        """Strong competent 2-stage classical baseline:
        Uses exact PDE (via pde.ic/pde.pde3d), exact Gaussian blur, exact trilinear shift,
        affine gain + background + censoring, and MRI fseg1loss/fseg2loss,
        but uses a classical fixed-power quadratic void (p=2 -> w*(1-alpha*w^2)) and
        2-step rigid shift estimation (rather than joint nonlinear (alpha, p, delta) coupling).
        """
        from scipy.ndimage import gaussian_filter, shift
        from scipy.optimize import minimize, minimize_scalar
        d = self.dataset
        phi, xyz, pet, valid, sigma = d.phi, d.xyz, d.pet, d.valid, float(d.sigma)
        tissue = phi >= 0.5
        obs_m = np.stack([d.flair, d.core])[:, tissue].astype(float)
        loc = xyz[valid] / 20.0
        meas = pet[valid]

        if np.any(d.core) and np.any(d.flair):
            c0 = 0.5 * (xyz[d.flair].mean(0) + xyz[d.core].mean(0))
        elif np.any(d.flair):
            c0 = xyz[d.flair].mean(0)
        else:
            c0 = np.zeros(3, dtype=np.float64)
        c0 = np.clip(c0, -11.5, 11.5)

        # Coarse 3x3 init via fseg1loss + fseg2loss
        best_c = np.inf
        d0, r0 = 12.0, 11.0
        for dd in (7.0, 12.0, 17.0):
            for rr in (9.0, 11.0, 13.0):
                w = pde._sim(dd, rr, c0, full=False)[0] * phi
                self.upredxdat = w.reshape(-1, 1)
                self.param['th1'] = 0.35
                self.param['th2'] = 0.65
                cc = float(self.fseg1loss()) + float(self.fseg2loss())
                if cc < best_c:
                    best_c, d0, r0 = cc, dd, rr

        # Vector x = [D, R, cx, cy, cz, th1, th2, g0, bg, alpha, gx, gy, gz] (fixed p=2, delta fixed per stage)
        scale = np.array([5., 2.5, 6., 6., 6., .08, .09, .1, .04, .32, .14, .14, .14])
        lo = np.array([5., 8., -12., -12., -12., .2, .5, .8, .02, 0., -.36, -.36, -.36])
        hi = np.array([19., 14., 12., 12., 12., .5, .8, 1.2, .17, .96, .36, .36, .36])
        x = np.array([d0, r0, c0[0], c0[1], c0[2], .35, .65, 1.0, .08, .35, 0., 0., 0.], dtype=np.float64)
        prior = x.copy()

        def solve_gn(x_init, delta_fixed, max_it=12):
            xv = np.clip(x_init, lo, hi)
            def eval_rj(z, jac=False):
                w = pde._sim(z[0], z[1], z[2:5], full=False)[0] * phi
                act = w * (1.0 - z[9] * (w * w))
                bl = gaussian_filter(act, sigma, mode="constant", truncate=3)
                base = shift(bl, delta_fixed, order=1, mode="grid-constant")[valid]
                gain = z[7] + loc @ z[10:13]
                raw = base * gain - z[8]
                active = ((meas > 0) | (raw > -0.006)) & ((meas < 1) | (raw < 1.006))
                rp = (raw - meas).copy()
                rp[meas == 0] += 0.006
                rp[meas == 1] -= 0.006
                rp[~active] = 0.0
                seg = smoothheaviside(w[tissue], z[5:7, None])
                r = np.r_[rp / 0.012, ((seg - obs_m) * 1.8).ravel(), (z - prior) / (scale * 2.0)]
                if not jac:
                    return r
                J = np.zeros((len(r), len(z)), order="F")
                N = len(rp); Jp = J[:N]; Js = J[N:-len(z)]
                slope = glob_smoothwidth * seg * (1.0 - seg)
                for k in range(5):
                    dx = 0.0002 * scale[k]; z2 = z.copy(); z2[k] += dx
                    dw = pde._sim(z2[0], z2[1], z2[2:5], full=False)[0] * phi
                    b2 = gaussian_filter(dw * (1.0 - z[9] * (dw * dw)), sigma, mode="constant", truncate=3)
                    Jp[:, k] = gain * (shift(b2, delta_fixed, order=1, mode="grid-constant")[valid] - base) / dx
                    Js[:, k] = (slope * ((dw - w)[tissue] / dx)).ravel()
                m = slope.shape[1]
                Js[:m, 5], Js[m:, 6] = -slope[0], -slope[1]
                Jp[:, 7], Jp[:, 8] = base, -1.0
                b_a = gaussian_filter(-w * w * w, sigma, mode="constant", truncate=3)
                Jp[:, 9] = gain * shift(b_a, delta_fixed, order=1, mode="grid-constant")[valid]
                Jp[:, 10:13] = base[:, None] * loc
                Jp[~active] = 0.0
                Jp /= 0.012
                Js *= 1.8
                J[-len(z):] = np.diag(1.0 / (scale * 2.0))
                return r, J

            damp = 6.0
            for _ in range(max_it):
                r, J = eval_rj(xv, True)
                Js_s = J * scale
                gram = Js_s.T @ Js_s
                grad = Js_s.T @ r
                cost = r @ r
                for _att in range(8):
                    step = np.linalg.solve(gram + damp * np.eye(len(xv)), grad)
                    tr_x = np.clip(xv - scale * step, lo, hi)
                    rc = eval_rj(tr_x, False)
                    if rc @ rc < cost:
                        xv = tr_x; damp = max(0.01, damp * 0.25); break
                    damp *= 5.0
                else:
                    break
                if cost - rc @ rc < 1e-5 * cost:
                    break
            return xv

        # Stage 1: fit PDE + affine PET + fixed p=2 void assuming delta=0
        x = solve_gn(x, np.zeros(3), max_it=10)

        # Stage 2: 2-step rigid PET shift registration holding PDE fixed
        w_mid = pde._sim(x[0], x[1], x[2:5], full=False)[0] * phi
        bl_mid = gaussian_filter(w_mid * (1.0 - x[9] * (w_mid * w_mid)), sigma, mode="constant", truncate=3)
        gain_mid = x[7] + loc @ x[10:13]
        def sh_obj(dv):
            base = shift(bl_mid, dv, order=1, mode="grid-constant")[valid]
            pred = np.clip(base * gain_mid - x[8], 0.0, 1.0)
            return float(np.mean((pred - meas) ** 2))
        res_sh = minimize(sh_obj, np.zeros(3), method="Nelder-Mead", options={"maxiter": 40, "xatol": 0.01})
        delta_hat = np.clip(res_sh.x, -0.78, 0.78)

        # Stage 3: re-fit PDE + affine PET with estimated delta_hat
        x = solve_gn(x, delta_hat, max_it=12)

        # Final 1D cutoff calibration directly via fseg1loss / fseg2loss
        w_fin = pde._sim(x[0], x[1], x[2:5], full=False)[0] * phi
        self.upredxdat = w_fin.reshape(-1, 1)
        def f1(t):
            self.param['th1'] = float(t)
            return float(self.fseg1loss())
        def f2(t):
            self.param['th2'] = float(t)
            return float(self.fseg2loss())
        th1 = float(minimize_scalar(f1, bounds=(0.2, 0.5), method="bounded").x)
        th2 = float(minimize_scalar(f2, bounds=(0.5, 0.8), method="bounded").x)
        return np.array([x[0], x[1], x[2], x[3], x[4], th1, th2], dtype=np.float64)
'''

def patch(path, append_code):
    text = path.read_text(encoding="utf-8")
    marker = "    # Extension point"
    idx = text.index(marker) + len(marker)
    path.write_text(text[:idx] + "\n" + append_code.lstrip("\n"), encoding="utf-8")

patch(WORKSPACE / "glioma.py", GLIOMA_APPEND)
patch(WORKSPACE / "losses.py", LOSSES_APPEND)
print("Applied Control 4 (strong-competent-baseline)")
