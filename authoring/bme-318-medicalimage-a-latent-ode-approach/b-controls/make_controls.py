#!/usr/bin/env python3
"""Generate the 5 independent Role B wrong controls in authoring/.../b-controls/."""
import pathlib

TASK_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-318-medicalimage-a-latent-ode-approach")
CTRL_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-318-medicalimage-a-latent-ode-approach/b-controls")
CTRL_DIR.mkdir(parents=True, exist_ok=True)

starter = (TASK_DIR / "environment" / "modules.py").read_text()
marker = "# --- posterior extension ---"
prefix = starter[: starter.index(marker) + len(marker)] + "\n"

# Control 1: nop (exact untouched starter)
(CTRL_DIR / "ctrl1_nop_modules.py").write_text(starter)

# Control 2: standalone-bypass (returns nominal mean + zero clocks, ignores observations)
ctrl2 = prefix + '''
class PosteriorEncoder(nn.Module):
    def forward(self, case):
        z = np.array(case["mean"], dtype=np.float64, copy=True)
        clocks = np.zeros((6, 2), dtype=np.float64)
        return (z, clocks)
'''
(CTRL_DIR / "ctrl2_standalone_bypass_modules.py").write_text(ctrl2)

# Control 3: decoupled / naive (fits Z + smooth 3D translation via Huber IRLS, ignores clocks & rotation)
ctrl3 = prefix + '''
class PosteriorEncoder(nn.Module):
    def forward(self, case):
        ed = case["ed"]
        fields = case["fields"]
        bank = case["bank"]
        mean = case["mean"]
        scale = case["scale"]
        times = case["times"]
        xyz = case["xyz"]
        T = len(times)
        obs = xyz.reshape(T, 2, R, A, 3)
        ed_s = ed[:, :N, :].reshape(2, R, A, 3)
        f_s = fields[:N, :, :].reshape(R, A, 3, 8)
        y = obs - ed_s[None]
        valid = np.isfinite(y[..., 0])

        c_t = np.cos(2.0 * np.pi * times)
        s_t = np.sin(2.0 * np.pi * times)
        B_t = np.stack([np.ones(T), c_t, s_t], axis=-1)
        dr = sample(bank, times)  # ignores slice clocks

        n_pose_s = 9  # 3D translation only, ignores in-plane rotation
        n_par = 48 + R * n_pose_s
        P_des = np.zeros((T, 2, R, A, 3, n_pose_s), dtype=np.float64)
        for axis in range(3):
            for h in range(3):
                P_des[:, :, :, :, axis, axis * 3 + h] = B_t[:, h][:, None, None, None]

        Z = mean.copy()
        pose = np.zeros((R, n_pose_s), dtype=np.float64)
        prior_prec = np.zeros(n_par, dtype=np.float64)
        sc_flat = np.broadcast_to(scale[None], (2, 8, 3)).reshape(-1)
        prior_prec[:48] = 1.0 / (sc_flat ** 2)
        prior_prec[48:] = 1.0 / (10.0 ** 2)
        w_pt = valid.astype(np.float64)

        for it in range(5):
            pred = np.zeros((T, 2, R, A, 3), dtype=np.float64)
            for s in range(R):
                pred[:, :, s] = (
                    np.einsum("ack,bkp,tp->tbac", f_s[s], Z, dr)
                    + np.einsum("tbacm,m->tbac", P_des[:, :, s], pose[s])
                )
            res = np.where(valid[..., None], y - pred, 0.0)
            sig = 0.55
            if it >= 1:
                vr = res[valid]
                sig = max(0.35, min(1.0, float(np.median(np.abs(vr))) * 1.4826))
                rn = np.linalg.norm(res, axis=-1)
                w_pt = np.where(valid, np.minimum(1.0, (1.8 * sig) / np.maximum(rn, 1e-12)), 0.0)

            H = np.diag(prior_prec)
            g = np.zeros(n_par, dtype=np.float64)
            g[:48] = -prior_prec[:48] * (Z - mean).reshape(-1)
            g[48:] = -prior_prec[48:] * pose.reshape(-1)
            s2 = sig ** 2
            for s in range(R):
                p_off = 48 + s * n_pose_s
                fs = f_s[s]
                for b in range(2):
                    z_off = b * 24
                    for t in range(T):
                        w = w_pt[t, b, s]
                        idx = w > 1e-6
                        if not idx.any():
                            continue
                        M = int(idx.sum())
                        w3 = np.repeat(w[idx], 3) / s2
                        r_vec = res[t, b, s, idx].reshape(-1)
                        JZ = (fs[idx, :, :, None] * dr[t][None, None, None, :]).reshape(3 * M, 24)
                        JP = P_des[t, b, s, idx].reshape(3 * M, n_pose_s)
                        Jloc = np.concatenate([JZ, JP], axis=1)
                        col_idx = np.concatenate([np.arange(z_off, z_off + 24), np.arange(p_off, p_off + n_pose_s)])
                        WJ = w3[:, None] * Jloc
                        H[np.ix_(col_idx, col_idx)] += Jloc.T @ WJ
                        g[col_idx] += WJ.T @ r_vec
            H[np.diag_indices_from(H)] += 1e-4
            step = np.linalg.solve(H, g)
            Z += step[:48].reshape(2, 8, 3)
            pose += step[48:].reshape(R, n_pose_s)

        return (Z.astype(np.float64), np.zeros((6, 2), dtype=np.float64))
'''
(CTRL_DIR / "ctrl3_decoupled_no_clocks_modules.py").write_text(ctrl3)

# Control 4: strong-competent-baseline
# Full bug-free joint Gauss-Newton solver modeling Z (48) + zero-mean clocks d & e (10)
# + full 4-DOF smooth breath-hold pose (72) + MAP prior + standard Huber IRLS on point residuals,
# WITHOUT contour-level GLS covariance and WITHOUT hierarchical/redescending slice-jump rejection.
ctrl4 = prefix + '''
def _ctrl4_sample_and_deriv(bank, t):
    f = (t % 1.0) * P
    j = np.floor(f).astype(np.int64)
    frac = (f - j)[..., None]
    j0 = j % P
    j1 = (j + 1) % P
    val = bank[j0] + frac * (bank[j1] - bank[j0])
    deriv = (bank[j1] - bank[j0]) * float(P)
    return val, deriv


class PosteriorEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        b_zm = np.zeros((R, R - 1), dtype=np.float64)
        for i in range(R - 1):
            b_zm[i, i] = 1.0
            b_zm[R - 1, i] = -1.0
        self._b_zm = b_zm

    def forward(self, case):
        ed = case["ed"]
        fields = case["fields"]
        bank = case["bank"]
        mean = case["mean"]
        scale = case["scale"]
        times = case["times"]
        xyz = case["xyz"]
        T = len(times)
        B_ZM = self._b_zm

        obs = xyz.reshape(T, 2, R, A, 3)
        ed_s = ed[:, :N, :].reshape(2, R, A, 3)
        f_s = fields[:N, :, :].reshape(R, A, 3, 8)
        y = obs - ed_s[None]
        valid = np.isfinite(y[..., 0])

        c_t = np.cos(2.0 * np.pi * times)
        s_t = np.sin(2.0 * np.pi * times)
        B_t = np.stack([np.ones(T), c_t, s_t], axis=-1)
        rot_vec = np.stack([-ed_s[..., 1], ed_s[..., 0], np.zeros_like(ed_s[..., 0])], axis=-1)

        n_pose_s = 12
        n_clk = 10
        n_par = 48 + n_clk + R * n_pose_s
        P_des = np.zeros((T, 2, R, A, 3, n_pose_s), dtype=np.float64)
        for axis in range(3):
            for h in range(3):
                P_des[:, :, :, :, axis, axis * 3 + h] = B_t[:, h][:, None, None, None]
        for h in range(3):
            P_des[:, :, :, :, :, 9 + h] = B_t[:, h][:, None, None, None, None] * rot_vec[None]

        Z = mean.copy()
        cl_free = np.zeros(n_clk, dtype=np.float64)
        pose = np.zeros((R, n_pose_s), dtype=np.float64)

        prior_prec = np.zeros(n_par, dtype=np.float64)
        sc_flat = np.broadcast_to(scale[None], (2, 8, 3)).reshape(-1)
        prior_prec[:48] = 1.0 / (sc_flat ** 2)
        prior_prec[48 : 48 + n_clk] = 1.0 / (0.10 ** 2)
        prior_prec[48 + n_clk :] = 1.0 / (10.0 ** 2)

        w_pt = valid.astype(np.float64)
        sig = 0.55

        for it in range(7):
            d = B_ZM @ cl_free[:5]
            e = B_ZM @ cl_free[5:10]
            pred = np.zeros((T, 2, R, A, 3), dtype=np.float64)
            dr_all = np.zeros((R, T, 3), dtype=np.float64)
            ddr_all = np.zeros((R, T, 3), dtype=np.float64)
            for s in range(R):
                ts = times + d[s] + e[s] * s_t
                dr, ddr = _ctrl4_sample_and_deriv(bank, ts)
                dr_all[s] = dr
                ddr_all[s] = ddr
                pred[:, :, s] = (
                    np.einsum("ack,bkp,tp->tbac", f_s[s], Z, dr)
                    + np.einsum("tbacm,m->tbac", P_des[:, :, s], pose[s])
                )

            res = np.where(valid[..., None], y - pred, 0.0)
            if it >= 1:
                vr = res[valid]
                sig = max(0.35, min(1.0, float(np.median(np.abs(vr))) * 1.4826))
                rn = np.linalg.norm(res, axis=-1)
                w_pt = np.where(valid, np.minimum(1.0, (1.8 * sig) / np.maximum(rn, 1e-12)), 0.0)

            H = np.diag(prior_prec)
            g = np.zeros(n_par, dtype=np.float64)
            g[:48] = -prior_prec[:48] * (Z - mean).reshape(-1)
            g[48 : 48 + n_clk] = -prior_prec[48 : 48 + n_clk] * cl_free
            g[48 + n_clk :] = -prior_prec[48 + n_clk :] * pose.reshape(-1)
            s2 = sig ** 2

            for s in range(R):
                dr = dr_all[s]
                ddr = ddr_all[s]
                fs = f_s[s]
                p_off = 48 + n_clk + s * n_pose_s
                d_ts = np.einsum("ack,bkp,tp->tbac", fs, Z, ddr)
                for b in range(2):
                    z_off = b * 24
                    for t in range(T):
                        w = w_pt[t, b, s]
                        idx = w > 1e-6
                        if not idx.any():
                            continue
                        M = int(idx.sum())
                        w3 = np.repeat(w[idx], 3) / s2
                        r_vec = res[t, b, s, idx].reshape(-1)
                        JZ = (fs[idx, :, :, None] * dr[t][None, None, None, :]).reshape(3 * M, 24)
                        dts_v = d_ts[t, b, idx].reshape(3 * M)
                        JP = P_des[t, b, s, idx].reshape(3 * M, n_pose_s)
                        Jloc = np.empty((3 * M, 24 + 10 + n_pose_s), dtype=np.float64)
                        Jloc[:, :24] = JZ
                        Jloc[:, 24:29] = dts_v[:, None] * B_ZM[s][None, :]
                        Jloc[:, 29:34] = (dts_v * s_t[t])[:, None] * B_ZM[s][None, :]
                        Jloc[:, 34:] = JP
                        col_idx = np.concatenate([
                            np.arange(z_off, z_off + 24),
                            np.arange(48, 58),
                            np.arange(p_off, p_off + n_pose_s),
                        ])
                        WJ = w3[:, None] * Jloc
                        H[np.ix_(col_idx, col_idx)] += Jloc.T @ WJ
                        g[col_idx] += WJ.T @ r_vec

            H[np.diag_indices_from(H)] += 1e-4
            step = np.linalg.solve(H, g)
            step_clk = step[48 : 48 + n_clk]
            max_c = float(np.max(np.abs(step_clk)))
            alpha = min(1.0, 0.03 / max_c) if max_c > 0.03 else 1.0
            Z += alpha * step[:48].reshape(2, 8, 3)
            cl_free += alpha * step_clk
            pose += alpha * step[48 + n_clk :].reshape(R, n_pose_s)
            d_now = np.clip(B_ZM @ cl_free[:5], -0.14, 0.14)
            d_now -= d_now.mean()
            cl_free[:5] = d_now[:5]
            e_now = np.clip(B_ZM @ cl_free[5:10], -0.14, 0.14)
            e_now -= e_now.mean()
            cl_free[5:10] = e_now[:5]

        d = B_ZM @ cl_free[:5]; d -= d.mean()
        e = B_ZM @ cl_free[5:10]; e -= e.mean()
        return (Z.astype(np.float64), np.column_stack([d, e]).astype(np.float64))
'''
(CTRL_DIR / "ctrl4_strong_huber_joint_modules.py").write_text(ctrl4)

# Control 5: strong-competent-baseline-v2 (full GLS + hierarchical slice-robust Cauchy + 4-DOF pose,
# but omits sinusoidal clock modulation e*sin(2pi t), solving only constant per-slice clock offset d)
ctrl5 = prefix + '''
def _ctrl5_sample_and_deriv(bank, t):
    f = (t % 1.0) * P
    j = np.floor(f).astype(np.int64)
    frac = (f - j)[..., None]
    j0 = j % P
    j1 = (j + 1) % P
    val = bank[j0] + frac * (bank[j1] - bank[j0])
    deriv = (bank[j1] - bank[j0]) * float(P)
    return val, deriv


class PosteriorEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        b_zm = np.zeros((R, R - 1), dtype=np.float64)
        for i in range(R - 1):
            b_zm[i, i] = 1.0
            b_zm[R - 1, i] = -1.0
        self._b_zm = b_zm

    def forward(self, case):
        ed = case["ed"]
        fields = case["fields"]
        bank = case["bank"]
        mean = case["mean"]
        scale = case["scale"]
        times = case["times"]
        xyz = case["xyz"]
        T = len(times)
        B_ZM = self._b_zm

        obs = xyz.reshape(T, 2, R, A, 3)
        ed_s = ed[:, :N, :].reshape(2, R, A, 3)
        f_s = fields[:N, :, :].reshape(R, A, 3, 8)
        f0 = f_s[:, :, :, 0]
        y = obs - ed_s[None]
        valid = np.isfinite(y[..., 0])

        c_t = np.cos(2.0 * np.pi * times)
        s_t = np.sin(2.0 * np.pi * times)
        B_t = np.stack([np.ones(T), c_t, s_t], axis=-1)
        rot_vec = np.stack([-ed_s[..., 1], ed_s[..., 0], np.zeros_like(ed_s[..., 0])], axis=-1)

        n_pose_s = 12
        n_clk = 5
        n_par = 48 + n_clk + R * n_pose_s
        P_des = np.zeros((T, 2, R, A, 3, n_pose_s), dtype=np.float64)
        for axis in range(3):
            for h in range(3):
                P_des[:, :, :, :, axis, axis * 3 + h] = B_t[:, h][:, None, None, None]
        for h in range(3):
            P_des[:, :, :, :, :, 9 + h] = B_t[:, h][:, None, None, None, None] * rot_vec[None]

        Z = mean.copy()
        cl_free = np.zeros(n_clk, dtype=np.float64)
        pose = np.zeros((R, n_pose_s), dtype=np.float64)

        prior_prec = np.zeros(n_par, dtype=np.float64)
        sc_flat = np.broadcast_to(scale[None], (2, 8, 3)).reshape(-1)
        prior_prec[:48] = 1.0 / (sc_flat ** 2)
        prior_prec[48 : 48 + n_clk] = 1.0 / (0.10 ** 2)
        prior_prec[48 + n_clk :] = 1.0 / (10.0 ** 2)

        w_pt = valid.astype(np.float64)
        sig = 0.55
        sig_c = 0.40

        for it in range(7):
            d = B_ZM @ cl_free
            pred = np.zeros((T, 2, R, A, 3), dtype=np.float64)
            dr_all = np.zeros((R, T, 3), dtype=np.float64)
            ddr_all = np.zeros((R, T, 3), dtype=np.float64)
            for s in range(R):
                dr, ddr = _ctrl5_sample_and_deriv(bank, times + d[s])
                dr_all[s] = dr
                ddr_all[s] = ddr
                pred[:, :, s] = (
                    np.einsum("ack,bkp,tp->tbac", f_s[s], Z, dr)
                    + np.einsum("tbacm,m->tbac", P_des[:, :, s], pose[s])
                )

            res = np.where(valid[..., None], y - pred, 0.0)
            if it >= 1:
                vr = res[valid]
                sig = max(0.35, min(1.0, float(np.median(np.abs(vr))) * 1.4826))
                rn = np.linalg.norm(res, axis=-1)
                w_new = np.zeros_like(w_pt)
                for s in range(R):
                    for t in range(T):
                        m_st = valid[t, :, s, :]
                        if not m_st.any():
                            continue
                        med_norm = float(np.linalg.norm(np.median(res[t, :, s, :][m_st], axis=0)))
                        sw = 1.0 if med_norm <= 2.2 * sig else (1e-4 if med_norm > 3.5 * sig else (2.2 * sig / med_norm) ** 2)
                        pt_w = 1.0 / (1.0 + (rn[t, :, s, :] / (2.5 * sig)) ** 2) ** 2
                        w_new[t, :, s, :] = np.where(m_st, sw * pt_w, 0.0)
                w_pt = w_new

            H = np.diag(prior_prec)
            g = np.zeros(n_par, dtype=np.float64)
            g[:48] = -prior_prec[:48] * (Z - mean).reshape(-1)
            g[48 : 48 + n_clk] = -prior_prec[48 : 48 + n_clk] * cl_free
            g[48 + n_clk :] = -prior_prec[48 + n_clk :] * pose.reshape(-1)
            s2 = sig ** 2
            c2 = sig_c ** 2

            for s in range(R):
                dr = dr_all[s]
                ddr = ddr_all[s]
                fs = f_s[s]
                u_s = f0[s]
                p_off = 48 + n_clk + s * n_pose_s
                d_ts = np.einsum("ack,bkp,tp->tbac", fs, Z, ddr)
                for b in range(2):
                    z_off = b * 24
                    for t in range(T):
                        w = w_pt[t, b, s]
                        idx = w > 1e-6
                        if not idx.any():
                            continue
                        M = int(idx.sum())
                        w3 = np.repeat(w[idx], 3) / s2
                        r_vec = res[t, b, s, idx].reshape(-1)
                        u_vec = u_s[idx].reshape(3 * M)
                        wu = w3 * u_vec
                        alpha_c = c2 / (1.0 + c2 * float(np.dot(u_vec, wu)))
                        JZ = (fs[idx, :, :, None] * dr[t][None, None, None, :]).reshape(3 * M, 24)
                        dts_v = d_ts[t, b, idx].reshape(3 * M)
                        JP = P_des[t, b, s, idx].reshape(3 * M, n_pose_s)
                        Jloc = np.empty((3 * M, 24 + 5 + n_pose_s), dtype=np.float64)
                        Jloc[:, :24] = JZ
                        Jloc[:, 24:29] = dts_v[:, None] * B_ZM[s][None, :]
                        Jloc[:, 29:] = JP
                        col_idx = np.concatenate([
                            np.arange(z_off, z_off + 24),
                            np.arange(48, 53),
                            np.arange(p_off, p_off + n_pose_s),
                        ])
                        WJ = w3[:, None] * Jloc
                        Jwu = Jloc.T @ wu
                        H[np.ix_(col_idx, col_idx)] += Jloc.T @ WJ - alpha_c * np.outer(Jwu, Jwu)
                        g[col_idx] += WJ.T @ r_vec - alpha_c * float(np.dot(wu, r_vec)) * Jwu

            H[np.diag_indices_from(H)] += 1e-4
            step = np.linalg.solve(H, g)
            step_clk = step[48 : 48 + n_clk]
            max_c = float(np.max(np.abs(step_clk)))
            alpha = min(1.0, 0.03 / max_c) if max_c > 0.03 else 1.0
            Z += alpha * step[:48].reshape(2, 8, 3)
            cl_free += alpha * step_clk
            pose += alpha * step[48 + n_clk :].reshape(R, n_pose_s)
            d_now = np.clip(B_ZM @ cl_free, -0.14, 0.14)
            d_now -= d_now.mean()
            cl_free = d_now[:5]

        d = B_ZM @ cl_free; d -= d.mean()
        return (Z.astype(np.float64), np.column_stack([d, np.zeros(R)]).astype(np.float64))
'''
(CTRL_DIR / "ctrl5_strong_no_clock_mod_modules.py").write_text(ctrl5)
print("Generated 5 controls in", CTRL_DIR)
