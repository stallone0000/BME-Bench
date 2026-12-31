"""Control 4: Strong competent 2-stage paired-stream baseline (contour pose+clocks+Z -> phase unwrap+gradient+Huber joint refinement).
Genuinely competent classical/GN solver that models breath-hold pose (translation + rotation), zero-mean clocks (d, e),
per-slice phase sign, per-slice phase offset, and spatial gradient (g, h), with Huber IRLS on both streams and physical hard-limit projection,
BUT does NOT model unmarked mid-beat view-sharing restarts or unmarked mid-beat phase packet splits/sign-flips."""

EXTENSION_CODE = r'''
class PosteriorEncoder(nn.Module):
    @staticmethod
    def _bank_deriv(bank, t):
        f = (t % 1.0) * P
        j = np.floor(f).astype(int)
        return P * (bank[(j + 1) % P] - bank[j % P])

    @staticmethod
    def _project_hard_limits(ed, fields, bank, z_hat, mean_z, clocks_hat):
        clocks = clocks_hat.copy()
        clocks -= clocks.mean(axis=0, keepdims=True)
        clocks[:, 0] = np.clip(clocks[:, 0], -0.145, 0.145)
        clocks[:, 1] = np.clip(clocks[:, 1], -0.145, 0.145)
        clocks -= clocks.mean(axis=0, keepdims=True)

        faces = topology()
        grid32 = np.arange(32, dtype=np.float64) / 32.0

        def _ok(z_cand):
            cine = decode(ed, fields, bank, z_cand, grid32)
            v0, v1, v2 = cine[:, :, faces[:, 0]], cine[:, :, faces[:, 1]], cine[:, :, faces[:, 2]]
            vols = np.einsum("tbic,tbic->tbi", v0, np.cross(v1, v2)).sum(-1) / 6000.0
            if float(vols.min()) < 12.5:
                return False
            ef = 1.0 - vols.min(axis=0) / np.maximum(vols[0], 1e-6)
            if float(ef.min()) < 0.11 or float(ef.max()) > 0.85:
                return False
            c128 = ed[None] + np.einsum("vck,bkp,tp->tbvc", fields, z_cand, bank, optimize=True)
            u = c128[:, :, faces[:, 1]] - c128[:, :, faces[:, 0]]
            v = c128[:, :, faces[:, 2]] - c128[:, :, faces[:, 0]]
            n = np.cross(u[0], v[0])
            dn = np.einsum("bfc,bfc->bf", n, n)
            if np.any(dn <= 0):
                return False
            ratio = np.einsum("tbfc,bfc->tbf", np.cross(u, v), n) / dn[None]
            return float(ratio.min()) > 0.06

        if _ok(z_hat):
            return z_hat, clocks
        for alpha in np.linspace(0.9, 0.0, 19):
            z_try = alpha * z_hat + (1.0 - alpha) * mean_z
            if _ok(z_try):
                return z_try, clocks
        return MEAN.copy(), clocks

    def forward(self, case):
        ed = np.asarray(case["ed"], dtype=np.float64)
        fields = np.asarray(case["fields"], dtype=np.float64)
        bank = np.asarray(case["bank"], dtype=np.float64)
        mean_z = np.asarray(case["mean"], dtype=np.float64)
        scale_z = np.asarray(case["scale"], dtype=np.float64)
        times = np.asarray(case["times"], dtype=np.float64)
        xyz = np.asarray(case["xyz"], dtype=np.float64)
        phase = np.asarray(case["phase"], dtype=np.float64)
        axes = np.asarray(case["axes"], dtype=np.float64)
        period = np.asarray(case["period"], dtype=np.float64)

        T = len(times)
        ed_r = ed[:, :N, :]
        F_r = fields[:N, :, :]
        disp_obs = xyz - ed_r[None]  # (T, 2, 72, 3)

        cos_t = np.cos(2.0 * np.pi * times)
        sin_t = np.sin(2.0 * np.pi * times)
        pb = np.stack([np.ones(T), cos_t, sin_t], axis=1)  # (T, 3)
        rot_vec = np.stack([-ed_r[:, :, 1], ed_r[:, :, 0], np.zeros_like(ed_r[:, :, 0])], axis=-1)  # (2, 72, 3)

        # ---- Stage 1: Contour-only Huber IRLS for Z + full breath-hold pose (trans + rot) + slice clocks ----
        z_cur = mean_z.copy()
        clocks = np.zeros((6, 2), dtype=np.float64)

        valid_xyz = np.isfinite(disp_obs[:, :, :, 0])
        t_idx, c_idx, v_idx = np.nonzero(valid_xyz)
        s_idx = v_idx // A
        y_xyz = disp_obs[t_idx, c_idx, v_idx, :]  # (M, 3)
        rv_sub = rot_vec[c_idx, v_idx, :]  # (M, 3)
        pb_sub = pb[t_idx]  # (M, 3)

        # Pose per slice: 3 trans axes * 3 harmonics + 1 rot * 3 harmonics = 12 params -> 72 total
        n_pose = 6 * 12
        n_p1 = 48 + n_pose
        reg1 = np.zeros(n_p1, dtype=np.float64)
        pw = 0.04 / np.maximum(scale_z.ravel(), 0.2) ** 2
        reg1[:24] = pw
        reg1[24:48] = pw
        reg1[48:] = 1e-3

        pose_params = np.zeros((6, 4, 3), dtype=np.float64)
        if len(t_idx) >= 30:
            for outer in range(3):
                # Compute per-slice drives at current clocks
                taus = (times[None, :] + clocks[:, 0:1] + clocks[:, 1:2] * sin_t[None, :]) % 1.0  # (6, T)
                dr_s = sample(bank, taus)  # (6, T, 3)
                D_sub = dr_s[s_idx, t_idx, :]  # (M, 3)
                F_sub = F_r[v_idx]  # (M, 3, 8)
                Az = np.einsum("mck,mp->mckp", F_sub, D_sub).reshape(len(t_idx), 3, 24)

                # Huber IRLS for (Z, pose)
                w = np.ones(len(t_idx), dtype=np.float64)
                for _ in range(3):
                    H = np.diag(reg1)
                    g = np.zeros(n_p1, dtype=np.float64)
                    g[:48] = reg1[:48] * mean_z.ravel()
                    # Build per-slice pose design (M, 3, 12): [tx*pb, ty*pb, tz*pb, rv*pb]
                    for s in range(6):
                        ms = (s_idx == s)
                        if not np.any(ms):
                            continue
                        ws = w[ms]
                        ys = y_xyz[ms]  # (Ms, 3)
                        pbs = pb_sub[ms]  # (Ms, 3)
                        rvs = rv_sub[ms]  # (Ms, 3)
                        Ms = int(ms.sum())
                        Ap = np.zeros((Ms, 3, 12), dtype=np.float64)
                        Ap[:, 0, 0:3] = pbs
                        Ap[:, 1, 3:6] = pbs
                        Ap[:, 2, 6:9] = pbs
                        Ap[:, :, 9:12] = rvs[:, :, None] * pbs[:, None, :]
                        Ap_f = Ap.reshape(-1, 12)
                        w3 = np.repeat(ws, 3)
                        ys_f = ys.reshape(-1)
                        poff = 48 + s * 12
                        H[poff:poff+12, poff:poff+12] += (Ap_f * w3[:, None]).T @ Ap_f
                        g[poff:poff+12] += (Ap_f * w3[:, None]).T @ ys_f
                        cs_s = c_idx[ms]
                        Az_s = Az[ms]
                        for c in (0, 1):
                            mc = (cs_s == c)
                            if not np.any(mc):
                                continue
                            w3c = np.repeat(ws[mc], 3)
                            Az_c = Az_s[mc].reshape(-1, 24)
                            Ap_c = Ap[mc].reshape(-1, 12)
                            yc = ys[mc].reshape(-1)
                            off = c * 24
                            H[off:off+24, off:off+24] += (Az_c * w3c[:, None]).T @ Az_c
                            g[off:off+24] += (Az_c * w3c[:, None]).T @ yc
                            cr = (Az_c * w3c[:, None]).T @ Ap_c
                            H[off:off+24, poff:poff+12] += cr
                            H[poff:poff+12, off:off+24] += cr.T
                    sol = np.linalg.solve(H, g)
                    z_cur = sol[:48].reshape(2, 8, 3)
                    pose_params = sol[48:].reshape(6, 4, 3)
                    # Predict and update Huber weights
                    pred = np.einsum("mck,mk->mc", Az, sol[:48].reshape(2, 24)[c_idx])
                    tr_p = np.einsum("mk,mck->mc", pb_sub, pose_params[s_idx, :3, :])
                    rot_p = np.einsum("mk,mk->m", pb_sub, pose_params[s_idx, 3, :])
                    pred = pred + tr_p + rot_p[:, None] * rv_sub
                    res = np.linalg.norm(y_xyz - pred, axis=-1)
                    w = np.where(res <= 1.1, 1.0, 1.1 / np.maximum(res, 1e-8))

                # Update slice clocks (d_s, e_s) via 2x2 Gauss-Newton per slice, then project zero mean
                for s in range(6):
                    ms = (s_idx == s)
                    if int(ms.sum()) < 15:
                        continue
                    ts = t_idx[ms]
                    cs = c_idx[ms]
                    vs = v_idx[ms]
                    ys = y_xyz[ms]
                    ws = w[ms]
                    pbs = pb_sub[ms]
                    rvs = rv_sub[ms]
                    tr_p = np.einsum("mk,ck->mc", pbs, pose_params[s, :3, :])
                    rot_p = pbs @ pose_params[s, 3, :]
                    y_adj = ys - tr_p - rot_p[:, None] * rvs

                    for _ in range(2):
                        tau_s = (times + clocks[s, 0] + clocks[s, 1] * sin_t) % 1.0
                        dr = sample(bank, tau_s)
                        ddr = self._bank_deriv(bank, tau_s)
                        D_pred = np.einsum("mck,mkp,mp->mc", F_r[vs], z_cur[cs], dr[ts])
                        dD = np.einsum("mck,mkp,mp->mc", F_r[vs], z_cur[cs], ddr[ts])
                        err = y_adj - D_pred
                        J = np.stack([dD, dD * sin_t[ts, None]], axis=-1)  # (Ms, 3, 2)
                        H2 = np.einsum("mci,mcj,m->ij", J, J, ws) + np.diag([20.0, 30.0])
                        g2 = np.einsum("mci,mc,m->i", J, err, ws)
                        step = np.clip(np.linalg.solve(H2, g2), -0.025, 0.025)
                        clocks[s] += step
                clocks -= clocks.mean(axis=0, keepdims=True)
                clocks[:, 0] = np.clip(clocks[:, 0], -0.09, 0.09)
                clocks[:, 1] = np.clip(clocks[:, 1], -0.07, 0.07)
                clocks -= clocks.mean(axis=0, keepdims=True)

        # ---- Stage 2: Paired Phase Stream Fusion (single-packet model per slice: sign p, offset b, gradient g,h) ----
        valid_ph = np.isfinite(phase)
        if int(valid_ph.sum()) >= 50:
            # Determine global sign p_s in {-1, +1} per slice by checking wrapped circular coherence with Stage 1 D
            p_slice = np.ones(6, dtype=np.float64)
            b_slice = np.zeros((6, 3), dtype=np.float64)
            gh_slice = np.zeros((6, 3, 2), dtype=np.float64)

            for s in range(6):
                sl = slice(12 * s, 12 * (s + 1))
                tau_s = (times + clocks[s, 0] + clocks[s, 1] * sin_t) % 1.0
                dr = sample(bank, tau_s)
                D_s = np.einsum("vck,bkp,tp->tbvc", F_r[sl], z_cur, dr, optimize=True)
                proj = np.einsum("mc,tbvc->tbvm", axes[s], D_s)
                ph_s = phase[:, :, sl, :]
                best_score = -1.0
                best_p = 1.0
                best_b = np.zeros(3)
                for p_cand in (1.0, -1.0):
                    score = 0.0
                    b_cand = np.zeros(3)
                    for m in range(3):
                        vm = np.isfinite(ph_s[:, :, :, m])
                        if not np.any(vm):
                            continue
                        ang = ph_s[:, :, :, m][vm] - (2.0 * np.pi / period[s, m]) * (p_cand * proj[:, :, :, m][vm])
                        c_mean = np.mean(np.exp(1j * ang))
                        score += abs(c_mean)
                        b_cand[m] = (period[s, m] / (2.0 * np.pi)) * np.angle(c_mean)
                    if score > best_score:
                        best_score = score
                        best_p = p_cand
                        best_b = b_cand
                p_slice[s] = best_p
                b_slice[s] = best_b

            # Alternating Gauss-Newton refinement of (Z, b, g, h) and clocks on unwrapped phase + weak contour anchor
            x_norm = ed_r[:, :, 0] / 50.0
            y_norm = ed_r[:, :, 1] / 28.0
            Q_zm = np.linalg.qr(np.eye(6) - 1.0 / 6.0)[0][:, :5]  # (6, 5)

            for it in range(5):
                # Re-unwrap phase residuals around current (z_cur, clocks, b_slice, gh_slice)
                # Build linear system for Z (48) + per-slice (b, g, h) (6*9=54) + clocks (10) = 112
                n_tot = 48 + 54 + 10
                H = np.zeros((n_tot, n_tot), dtype=np.float64)
                g_vec = np.zeros(n_tot, dtype=np.float64)
                # Weak prior on Z centered on Stage-1 z_cur
                H[:48, :48] += np.diag(np.tile(0.25 / np.maximum(scale_z.ravel(), 0.2) ** 2, 2))
                H[48:102, 48:102] += np.eye(54) * 1e-4
                H[102:, 102:] += np.eye(10) * 15.0

                for s in range(6):
                    sl = slice(12 * s, 12 * (s + 1))
                    tau_s = (times + clocks[s, 0] + clocks[s, 1] * sin_t) % 1.0
                    dr = sample(bank, tau_s)
                    ddr = self._bank_deriv(bank, tau_s)
                    D_s = np.einsum("vck,bkp,tp->tbvc", F_r[sl], z_cur, dr, optimize=True)
                    dD_s = np.einsum("vck,bkp,tp->tbvc", F_r[sl], z_cur, ddr, optimize=True)
                    proj = np.einsum("mc,tbvc->tbvm", axes[s], D_s)
                    dproj = np.einsum("mc,tbvc->tbvm", axes[s], dD_s)
                    ph_s = phase[:, :, sl, :]
                    xs = x_norm[:, sl]
                    ys = y_norm[:, sl]
                    F_rot = np.einsum("mc,vck->vmk", axes[s], F_r[sl])  # (12, 3, 8)
                    ps = p_slice[s]

                    for m in range(3):
                        vm = np.isfinite(ph_s[:, :, :, m])
                        if not np.any(vm):
                            continue
                        ts, cs, as_ = np.nonzero(vm)
                        Pm = period[s, m]
                        pred_mm = (
                            ps * proj[ts, cs, as_, m]
                            + b_slice[s, m]
                            + gh_slice[s, m, 0] * xs[cs, as_]
                            + gh_slice[s, m, 1] * ys[cs, as_]
                        )
                        obs_mm = ph_s[ts, cs, as_, m] * (Pm / (2.0 * np.pi))
                        # Wrapped residual in mm in [-Pm/2, Pm/2]
                        u_res = (obs_mm - pred_mm) / Pm
                        res_mm = Pm * (u_res - np.floor(u_res + 0.5))
                        # Huber weight
                        delta_h = 0.45
                        wt = np.where(np.abs(res_mm) <= delta_h, 1.0, delta_h / np.maximum(np.abs(res_mm), 1e-8))
                        wt /= 0.18 ** 2

                        M_obs = len(ts)
                        J = np.zeros((M_obs, n_tot), dtype=np.float64)
                        # d/dZ
                        Az_m = ps * np.einsum("mk,mp->mkp", F_rot[as_, m, :], dr[ts]).reshape(M_obs, 24)
                        m0 = (cs == 0)
                        m1 = ~m0
                        J[m0, :24] = Az_m[m0]
                        J[m1, 24:48] = Az_m[m1]
                        # d/d(b, g, h)
                        noff = 48 + (s * 3 + m) * 3
                        J[:, noff] = 1.0
                        J[:, noff + 1] = xs[cs, as_]
                        J[:, noff + 2] = ys[cs, as_]
                        # d/d(clocks)
                        dp = ps * dproj[ts, cs, as_, m]
                        J[:, 102:107] = dp[:, None] * Q_zm[s][None, :]
                        J[:, 107:112] = (dp * sin_t[ts])[:, None] * Q_zm[s][None, :]

                        Jw = J * wt[:, None]
                        H += Jw.T @ J
                        g_vec += Jw.T @ res_mm

                step = np.linalg.solve(H, g_vec)
                z_cur = z_cur + step[:48].reshape(2, 8, 3)
                nb = step[48:102].reshape(6, 3, 3)
                b_slice += nb[:, :, 0]
                gh_slice += nb[:, :, 1:]
                d_step = np.clip(Q_zm @ step[102:107], -0.025, 0.025)
                e_step = np.clip(Q_zm @ step[107:112], -0.025, 0.025)
                clocks[:, 0] += d_step
                clocks[:, 1] += e_step
                clocks -= clocks.mean(axis=0, keepdims=True)
                clocks[:, 0] = np.clip(clocks[:, 0], -0.095, 0.095)
                clocks[:, 1] = np.clip(clocks[:, 1], -0.075, 0.075)
                clocks -= clocks.mean(axis=0, keepdims=True)

        return self._project_hard_limits(ed, fields, bank, z_cur, mean_z, clocks)
'''
