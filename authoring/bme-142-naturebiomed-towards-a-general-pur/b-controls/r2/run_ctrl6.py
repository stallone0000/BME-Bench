"""Run Control 6: super-strong 2-step nonlinear image-registration + GP + Cauchy-IRLS causal baseline."""
import json
import shutil
import subprocess
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-142-naturebiomed-towards-a-general-pur")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
OUT_ROOT = Path("/data/shared/benchmarks/bme-bench/authoring/bme-142-naturebiomed-towards-a-general-pur/b-controls/r2")
IMAGE_TAG = "bmebench-b-bme-142-naturebiomed-towards-a-general-pur:verify"

STARTER_VOLUME = (ENV_DIR / "volume.py").read_text()
MARKER = "    def forward_decoder(self, y, packet):\n"
PREFIX = STARTER_VOLUME[: STARTER_VOLUME.index(MARKER) + len(MARKER)]

HELPER = r'''"""Strong 2-step causal solver: nonlinear Gauss-Newton (delta, psi) image registration + GP + Cauchy IRLS,
but without unknown transmit calibration b[U], unknown leakage offset h[E], or full-echo readout transient gating."""
import numpy as np


def _interp1d_clamped(f, u):
    w = f.shape[0]
    u_c = np.clip(u, 0.0, w - 1.0)
    i0 = np.floor(u_c).astype(np.int64)
    i1 = np.minimum(i0 + 1, w - 1)
    frac = u_c - i0
    return (1.0 - frac) * f[i0] + frac * f[i1]


def _trilinear(vol, px, py, pz):
    D, H, W = vol.shape
    px_c = np.clip(px, 0.0, D - 1.0)
    py_c = np.clip(py, 0.0, H - 1.0)
    pz_c = np.clip(pz, 0.0, W - 1.0)
    x0 = np.floor(px_c).astype(np.int64)
    x1 = np.minimum(x0 + 1, D - 1)
    fx = px_c - x0
    y0 = np.floor(py_c).astype(np.int64)
    y1 = np.minimum(y0 + 1, H - 1)
    fy = py_c - y0
    z0 = np.floor(pz_c).astype(np.int64)
    z1 = np.minimum(z0 + 1, W - 1)
    fz = pz_c - z0
    c00 = vol[x0, y0, z0] * (1.0 - fz) + vol[x0, y0, z1] * fz
    c01 = vol[x0, y1, z0] * (1.0 - fz) + vol[x0, y1, z1] * fz
    c10 = vol[x1, y0, z0] * (1.0 - fz) + vol[x1, y0, z1] * fz
    c11 = vol[x1, y1, z0] * (1.0 - fz) + vol[x1, y1, z1] * fz
    c0 = c00 * (1.0 - fy) + c01 * fy
    c1 = c10 * (1.0 - fy) + c11 * fy
    return c0 * (1.0 - fx) + c1 * fx


def solve_strong_2step(y_np, packet):
    D, H, W, T = map(int, packet["shape"])
    E = 3
    maps = np.asarray(packet["maps"], dtype=np.float64)
    K = maps.shape[0]
    M = int(packet["split"])
    te_r = np.asarray(packet["te"], dtype=np.float64) / 30.0
    tr = float(packet["tr"])
    timing = np.asarray(packet["timing"], dtype=np.float64)
    t1 = np.asarray(packet["t1"], dtype=np.float64)
    flip = np.asarray(packet["flip"], dtype=np.float64)
    mix = np.asarray(packet["mix"], dtype=np.float64)
    delta_nav = np.asarray(packet["delta"], dtype=np.float64)
    anat = np.asarray(packet["anat"], dtype=np.float64)
    b0_basis = np.asarray(packet["b0_basis"], dtype=np.float64)
    b0_motion = np.asarray(packet["b0_motion"], dtype=np.float64)
    b0_amp = np.asarray(packet["b0_amp"], dtype=np.float64)
    pe_scale = np.asarray(packet["pe_scale"], dtype=np.float64)
    design = np.asarray(packet["design"], dtype=np.float64)
    amp = np.asarray(packet["amp"], dtype=np.float64)
    tau = np.asarray(packet["tau"], dtype=np.float64)
    coil = np.asarray(packet["coil"], dtype=np.float64)
    drift = np.asarray(packet["drift"], dtype=np.float64)
    sd = np.asarray(packet["sd"], dtype=np.float64)

    R_dim = b0_basis.shape[0]
    J_dim = coil.shape[0]
    P_dim = drift.shape[0]
    G_dim = E * J_dim * P_dim
    V_vox = D * H * W
    b0_grad = np.gradient(b0_basis, axis=2)  # (R, D, H, W)

    idx = np.arange(T, dtype=np.float64)
    dt = (idx[:, None] - idx[None, :]) * tr
    Sigma_c = np.zeros((K, T, T), dtype=np.float64)
    for k in range(K):
        Sig_u = (amp[k] ** 2) * (np.exp(-0.5 * (dt / tau[k]) ** 2) + 0.0001 * np.eye(T))
        Sigma_c[k] = design[k] @ design[k].T + Sig_u

    ii, jj, zz = np.meshgrid(
        np.arange(D, dtype=np.float64),
        np.arange(H, dtype=np.float64),
        np.arange(W, dtype=np.float64),
        indexing="ij",
    )
    wt_flat = np.broadcast_to(timing[None, None, :], (D, H, W)).ravel()
    j_p = (np.arange(H) + H // 2) % H
    z_p = (np.arange(W) + W // 2) % W
    coil_flat = coil.reshape(J_dim, V_vox)

    a0 = 0.85
    E_q = np.exp(-tr / t1)
    m0 = (1.0 - E_q) / (1.0 - E_q * np.cos(a0))
    m_state = m0.copy()
    q_idx = np.arange(W, dtype=np.float64)

    tot_dim = G_dim + K * T
    P_obs = np.zeros((tot_dim, tot_dim), dtype=np.float64)
    b_obs = np.zeros(tot_dim, dtype=np.float64)
    c_hat = np.zeros((K, T), dtype=np.float64)
    g_hat = np.zeros(G_dim, dtype=np.float64)
    delta_prev = np.zeros(3, dtype=np.float64)
    eta_prev = np.zeros(R_dim, dtype=np.float64)

    def eval_C0(delta_t, eta_t, m_cur, t_idx):
        d_z = delta_t[2]
        a_q = _interp1d_clamped(flip[:, t_idx], q_idx - d_z)
        R_q = 100.0 * np.log((m_cur * np.sin(a_q)) / (m0 * np.sin(a0)))
        S_t = _interp1d_clamped(R_q, q_idx + d_z)
        psi_t = b0_motion @ delta_t + eta_t
        w_t = np.einsum("rdhw,r->dhw", b0_basis, psi_t)
        dw_t = np.einsum("rdhw,r->dhw", b0_grad, psi_t)
        C_out = np.zeros((E, D, H, W), dtype=np.float64)
        for e in range(E):
            J_et = np.clip(1.0 + pe_scale[e] * dw_t, 0.15, 5.0)
            px = ii + delta_t[0]
            py = jj + delta_t[1] + pe_scale[e] * w_t
            pz = zz + delta_t[2]
            Se_A0 = _trilinear(anat, px, py, pz)
            l_et = 0.35 / (1.0 + np.exp(-mix[e, t_idx]))
            D0 = J_et * np.exp((Se_A0 + S_t[None, None, :]) / 100.0)
            D0_p = D0[:, j_p[:, None], z_p[None, :]]
            Y0 = (1.0 - l_et) * D0 + l_et * D0_p
            C_out[e] = 100.0 * np.log(np.maximum(Y0, 1e-12)) - anat
        return C_out, S_t, w_t, dw_t

    for t in range(T):
        # Step 1: Causal Gauss-Newton image registration of theta = [delta_t (3), eta_t (R)]
        obs_t = np.isfinite(y_np[:, :, :, :, t])
        theta = np.concatenate([delta_prev, eta_prev])
        if t == 0:
            theta[:3] = np.clip(delta_nav[0], -1.8, 1.8)
        n_par = 3 + R_dim
        if np.any(obs_t):
            # Subtract current drift prediction from y for registration
            D_cur = np.zeros((E, D, H, W), dtype=np.float64)
            for e in range(E):
                D_et = (coil_flat[:, None, :] * drift[None, :, t : t + 1]).reshape(J_dim * P_dim, V_vox)
                g_sl = slice(e * J_dim * P_dim, (e + 1) * J_dim * P_dim)
                D_cur[e] = (D_et.T @ g_hat[g_sl]).reshape(D, H, W)
            y_corr = y_np[:, :, :, :, t] - D_cur
            # 3 Gauss-Newton iterations with Cauchy weights
            eps_fd = 1e-3
            for _ in range(3):
                C0, _, _, _ = eval_C0(theta[:3], theta[3:], m_state, t)
                res = (y_corr - C0)[obs_t]
                scale_r = 3.5
                w_c = 1.0 / (1.0 + (res / scale_r) ** 2)
                J_mat = np.zeros((res.size, n_par), dtype=np.float64)
                for p_i in range(n_par):
                    th2 = theta.copy()
                    th2[p_i] += eps_fd
                    C2, _, _, _ = eval_C0(th2[:3], th2[3:], m_state, t)
                    J_mat[:, p_i] = ((C2 - C0)[obs_t]) / eps_fd
                Jw = J_mat * w_c[:, None]
                H_gn = Jw.T @ J_mat + np.diag(np.concatenate([np.full(3, 0.2), 1.0 / (b0_amp ** 2 + 1e-4)]))
                g_gn = Jw.T @ res - np.concatenate([0.2 * (theta[:3] - delta_prev), theta[3:] / (b0_amp ** 2 + 1e-4)])
                step = np.linalg.solve(H_gn, g_gn)
                step = np.clip(step, -0.6, 0.6)
                theta += step
                theta[:3] = np.clip(theta[:3], -2.0, 2.0)

        delta_t = theta[:3]
        eta_t = theta[3:]
        delta_prev = delta_t.copy()
        eta_prev = eta_t.copy()

        # Advance nominal Bloch spin state (b = 0)
        C0_all, S_t, w_t, dw_t = eval_C0(delta_t, eta_t, m_state, t)
        a_q_fin = _interp1d_clamped(flip[:, t], q_idx - delta_t[2])
        m_state = 1.0 - E_q + E_q * m_state * np.cos(a_q_fin)

        # Step 2: Linearized joint [G, c] update with per-voxel Cauchy IRLS (no full-echo gating, no b, no h)
        t_prev = max(t - 1, 0)
        c_prev_vec = c_hat[:, t_prev] if t > 0 else np.zeros(K)
        for e in range(E):
            ye = y_np[e, :, :, :, t]
            ok = np.isfinite(ye)
            if not np.any(ok):
                continue
            J_et = np.clip(1.0 + pe_scale[e] * dw_t, 0.15, 5.0)
            px = ii + delta_t[0]
            py = jj + delta_t[1] + pe_scale[e] * w_t
            pz = zz + delta_t[2]
            Se_A0 = _trilinear(anat, px, py, pz)
            l_et = 0.35 / (1.0 + np.exp(-mix[e, t]))
            D0 = J_et * np.exp((Se_A0 + S_t[None, None, :]) / 100.0)
            D0_p = D0[:, j_p[:, None], z_p[None, :]]
            Y0 = (1.0 - l_et) * D0 + l_et * D0_p
            w_self = (1.0 - l_et) * D0 / np.maximum(Y0, 1e-12)
            w_part = 1.0 - w_self

            W_maps = np.zeros((K, D, H, W), dtype=np.float64)
            for k in range(K):
                W_maps[k] = _trilinear(maps[k], px, py, pz)
            W_maps[:M] *= te_r[e]
            W_maps_p = W_maps[:, :, j_p[:, None], z_p[None, :]]
            W_mix = (w_self[None, ...] * W_maps + w_part[None, ...] * W_maps_p).reshape(K, V_vox)

            D_et = (coil_flat[:, None, :] * drift[None, :, t : t + 1]).reshape(J_dim * P_dim, V_vox)
            g_sl = slice(e * J_dim * P_dim, (e + 1) * J_dim * P_dim)
            ok_f = ok.ravel()
            res_raw = (ye - C0_all[e]).ravel()[ok_f]
            pred_init = (D_et[:, ok_f].T @ g_hat[g_sl]) + (W_mix[:, ok_f].T @ c_prev_vec)
            err = res_raw - pred_init
            c_scale = 2.5 * sd[e]
            w_cauchy = 1.0 / (1.0 + (err / c_scale) ** 2)
            iv = w_cauchy / (sd[e] ** 2)

            Dm = D_et[:, ok_f]
            Wm = W_mix[:, ok_f]
            wt_m = wt_flat[ok_f]
            Dm_w = Dm * iv[None, :]
            P_obs[g_sl, g_sl] += Dm_w @ Dm.T
            b_obs[g_sl] += Dm_w @ res_raw

            if t == 0:
                sl0 = slice(G_dim, G_dim + K)
                Wm_w = Wm * iv[None, :]
                P_obs[sl0, sl0] += Wm_w @ Wm.T
                P_gc = Dm_w @ Wm.T
                P_obs[g_sl, sl0] += P_gc
                P_obs[sl0, g_sl] += P_gc.T
                b_obs[sl0] += Wm_w @ res_raw
            else:
                H_cur = Wm * (1.0 - wt_m)[None, :]
                H_prv = Wm * wt_m[None, :]
                sl_c = slice(G_dim + t * K, G_dim + (t + 1) * K)
                sl_p = slice(G_dim + t_prev * K, G_dim + (t_prev + 1) * K)
                Hc_w = H_cur * iv[None, :]
                Hp_w = H_prv * iv[None, :]
                P_obs[sl_c, sl_c] += Hc_w @ H_cur.T
                P_obs[sl_p, sl_p] += Hp_w @ H_prv.T
                P_cp = Hc_w @ H_prv.T
                P_obs[sl_c, sl_p] += P_cp
                P_obs[sl_p, sl_c] += P_cp.T
                P_gc = Dm_w @ H_cur.T
                P_gp = Dm_w @ H_prv.T
                P_obs[g_sl, sl_c] += P_gc
                P_obs[sl_c, g_sl] += P_gc.T
                P_obs[g_sl, sl_p] += P_gp
                P_obs[sl_p, g_sl] += P_gp.T
                b_obs[sl_c] += Hc_w @ res_raw
                b_obs[sl_p] += Hp_w @ res_raw

        nt = t + 1
        dim = G_dim + nt * K
        P_tot = P_obs[:dim, :dim].copy()
        P_tot[np.arange(G_dim), np.arange(G_dim)] += 1.0
        for k in range(K):
            inv_S = np.linalg.inv(Sigma_c[k, :nt, :nt])
            idx_k = G_dim + np.arange(nt) * K + k
            P_tot[np.ix_(idx_k, idx_k)] += inv_S
        sol = np.linalg.solve(P_tot, b_obs[:dim])
        g_hat = sol[:G_dim]
        c_hat[:, t] = sol[G_dim + t * K : G_dim + (t + 1) * K]

    B = np.einsum("mt,mdhw->dhwt", c_hat[:M], maps[:M])
    N = np.einsum("nt,ndhw->dhwt", c_hat[M:], maps[M:])
    return np.stack([B, N], axis=0)
'''

cdir = OUT_ROOT / "ctrl6_strong_2step_image_reg"
ws = cdir / "workspace"
logs = cdir / "logs"
if cdir.exists():
    shutil.rmtree(cdir)
shutil.copytree(ENV_DIR, ws)
logs.mkdir(parents=True, exist_ok=True)
(ws / "strong_2step_solver.py").write_text(HELPER)
body = """        import numpy as np
        from strong_2step_solver import solve_strong_2step
        y_np = y.detach().cpu().numpy()
        out = solve_strong_2step(y_np, packet)
        d2, h2, w2 = self.grid_size
        t = y.size(-1)
        out_p = out.reshape(2, d2, 2, h2, 2, w2, 2, t).transpose(0, 1, 3, 5, 7, 2, 4, 6).reshape(2, d2, h2, w2, t, 8)
        return torch.from_numpy(np.ascontiguousarray(out_p, dtype=np.float64))
"""
(ws / "volume.py").write_text(PREFIX + body)

cmd = [
    "docker", "run", "--rm",
    "--cpus=2", "--memory=4g",
    "-v", f"{ws}:/workspace",
    "-v", f"{TESTS_DIR}:/tests:ro",
    "-v", f"{logs}:/logs/verifier",
    IMAGE_TAG,
    "bash", "/tests/test.sh",
]
proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
reward = (logs / "reward.txt").read_text().strip() if (logs / "reward.txt").is_file() else "MISSING"
res = json.loads((logs / "results.json").read_text()) if (logs / "results.json").is_file() else {}
print(f"=== ctrl6_strong_2step_image_reg === rc={proc.returncode} reward={reward} counts={res.get('counts')} elapsed={res.get('elapsed_sec')}s", flush=True)
if res.get("families"):
    failed_fams = [k for k, v in res["families"].items() if not v["passed"]]
    print(f"  failed_families ({len(failed_fams)}): {failed_fams}", flush=True)
if res.get("pooled_scores"):
    print(f"  pooled_scores: {res['pooled_scores']}", flush=True)
if res.get("regime_scores"):
    for r, sc in res["regime_scores"].items():
        print(f"  regime {r:10s}: " + " ".join(f"{k}={v:.4f}" for k, v in sc.items()), flush=True)
