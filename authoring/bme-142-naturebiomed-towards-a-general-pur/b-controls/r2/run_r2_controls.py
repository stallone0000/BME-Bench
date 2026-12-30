"""Run 5 independent Round-2 wrong controls against the frozen hidden verifier in Docker."""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-142-naturebiomed-towards-a-general-pur")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
OUT_ROOT = Path("/data/shared/benchmarks/bme-bench/authoring/bme-142-naturebiomed-towards-a-general-pur/b-controls/r2")
IMAGE_TAG = "bmebench-b-bme-142-naturebiomed-towards-a-general-pur:verify"

STARTER_VOLUME = (ENV_DIR / "volume.py").read_text()
MARKER = "    def forward_decoder(self, y, packet):\n"
PREFIX = STARTER_VOLUME[: STARTER_VOLUME.index(MARKER) + len(MARKER)]


def make_ctrl1_nop(ws: Path):
    # Untouched starter workspace
    pass


def make_ctrl2_standalone_bypass(ws: Path):
    # Compilable bypass: replaces Volume.forward to skip WindowBlock.restore & Volume.unpatch
    bypass_code = (
        '"""Bypassed module ignoring upstream window restoration."""\n'
        "import torch\nfrom torch import nn\n\n"
        "class Volume(nn.Module):\n"
        "    def __init__(self, shape):\n"
        "        super().__init__()\n"
        "        self.shape = tuple(map(int, shape))\n"
        "    def forward(self, packet):\n"
        "        d, h, w, t = self.shape\n"
        "        return torch.zeros((2, d, h, w, t), dtype=torch.float64)\n"
    )
    (ws / "volume.py").write_text(bypass_code)


def make_ctrl3_decoupled_static(ws: Path):
    # Valid causal, span-preserving, static per-frame multi-echo regression (no spin history, no leakage, no B0/warp, no drift, no temporal GP)
    body = """        import numpy as np
        d, h, w, t = map(int, packet['shape'])
        maps = np.asarray(packet['maps'], dtype=np.float64)
        K = maps.shape[0]
        M = int(packet['split'])
        te_r = np.asarray(packet['te'], dtype=np.float64) / 30.0
        sd = np.asarray(packet['sd'], dtype=np.float64)
        y_np = y.detach().cpu().numpy()  # (3, D, H, W, T)
        U_b = maps[:M].reshape(M, -1)
        U_n = maps[M:].reshape(K - M, -1)
        c_b = np.zeros((M, t), dtype=np.float64)
        c_n = np.zeros((K - M, t), dtype=np.float64)
        # Per-frame ridge regression directly on raw y (strictly causal, static, decoupled)
        for ti in range(t):
            A = np.zeros((K, K), dtype=np.float64)
            rhs = np.zeros(K, dtype=np.float64)
            for e in range(3):
                ye = y_np[e, :, :, :, ti].ravel()
                ok = np.isfinite(ye)
                if not np.any(ok):
                    continue
                H_e = np.vstack([te_r[e] * U_b[:, ok], U_n[:, ok]])
                iv = 1.0 / (sd[e] ** 2)
                A += iv * (H_e @ H_e.T)
                rhs += iv * (H_e @ ye[ok])
            A += 1.0 * np.eye(K)
            sol = np.linalg.solve(A, rhs)
            c_b[:, ti] = sol[:M]
            c_n[:, ti] = sol[M:]
        B = np.einsum('mt,mdhw->dhwt', c_b, maps[:M])
        N = np.einsum('nt,ndhw->dhwt', c_n, maps[M:])
        out = np.stack([B, N], axis=0)
        d2, h2, w2 = self.grid_size
        out_p = out.reshape(2, d2, 2, h2, 2, w2, 2, t).transpose(0, 1, 3, 5, 7, 2, 4, 6).reshape(2, d2, h2, w2, t, 8)
        return torch.from_numpy(np.ascontiguousarray(out_p, dtype=np.float64))
"""
    (ws / "volume.py").write_text(PREFIX + body)


def make_ctrl4_strong_competent_baseline(ws: Path):
    """Genuinely competent, bug-free, full-featured causal baseline using strong classical/decoupled heuristics:
    - Exact causal GP + design prior (full K*nt precision matrix per frame)
    - Causal navigator drift regression + robust jump/hold EWMA filtering for delta (NO joint image registration!)
    - Coupled B0 motion prediction psi = b0_motion @ delta_hat + Jacobian J (NO residual eta estimation!)
    - Nominal spoiled Bloch spin history S[z, t] using delta_hat_z with b=0 (NO transmit RF calibration b!)
    - Nominal pre-log SMS linearization with h=0 (NO unknown leakage calibration h!)
    - Causal receiver coil drift G estimation jointly with (B, N)
    - Backward-causal slice timing S_e(B), S_e(N)
    - Per-voxel Huber IRLS robustness (NO full-echo readout transient gating / NO joint nonlinear refinement!)
    """
    helper = r'''"""Strong competent classical/decoupled causal baseline."""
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


def solve_strong_competent(y_np, packet):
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
    nav_drift = np.asarray(packet["nav_drift"], dtype=np.float64)
    nav_sd = np.asarray(packet["nav_sd"], dtype=np.float64)
    anat = np.asarray(packet["anat"], dtype=np.float64)
    b0_basis = np.asarray(packet["b0_basis"], dtype=np.float64)
    b0_motion = np.asarray(packet["b0_motion"], dtype=np.float64)
    pe_scale = np.asarray(packet["pe_scale"], dtype=np.float64)
    design = np.asarray(packet["design"], dtype=np.float64)
    amp = np.asarray(packet["amp"], dtype=np.float64)
    tau = np.asarray(packet["tau"], dtype=np.float64)
    coil = np.asarray(packet["coil"], dtype=np.float64)
    drift = np.asarray(packet["drift"], dtype=np.float64)
    sd = np.asarray(packet["sd"], dtype=np.float64)

    J_dim = coil.shape[0]
    P_dim = drift.shape[0]
    U_dim = nav_drift.shape[0]
    G_dim = E * J_dim * P_dim
    V_vox = D * H * W

    # Precompute causal GP+design prior covariances Sigma_c[k, :T, :T]
    idx = np.arange(T, dtype=np.float64)
    dt = (idx[:, None] - idx[None, :]) * tr
    Sigma_c = np.zeros((K, T, T), dtype=np.float64)
    for k in range(K):
        Sig_u = (amp[k] ** 2) * (np.exp(-0.5 * (dt / tau[k]) ** 2) + 0.0001 * np.eye(T))
        Sigma_c[k] = design[k] @ design[k].T + Sig_u

    # Precompute coordinate grids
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

    # Bloch state (nominal b = 0)
    a0 = 0.85
    E_q = np.exp(-tr / t1)
    m0 = (1.0 - E_q) / (1.0 - E_q * np.cos(a0))
    m_state = m0.copy()
    q_idx = np.arange(W, dtype=np.float64)

    # Causal navigator robust tracker (EWMA + spike clip)
    delta_hat = np.zeros((T, 3), dtype=np.float64)
    # Information accumulator over [G (G_dim), c (K*T)]
    tot_dim = G_dim + K * T
    P_obs = np.zeros((tot_dim, tot_dim), dtype=np.float64)
    b_obs = np.zeros(tot_dim, dtype=np.float64)
    c_hat = np.zeros((K, T), dtype=np.float64)
    g_hat = np.zeros(G_dim, dtype=np.float64)

    for t in range(T):
        # 1. Causal navigator estimate (shrinkage against nav_drift + robust jump damping)
        if t == 0:
            # Shrink initial nav slightly toward 0 using nav_drift variance
            nd0 = nav_drift[:, 0]
            var_d = float(np.sum(nd0 ** 2))
            shrink = 1.0 / (1.0 + var_d / max(0.35, 1e-6))
            delta_hat[0] = np.clip(delta_nav[0] * shrink, -2.0, 2.0)
        else:
            raw_step = delta_nav[t] - delta_nav[t - 1]
            # Clip extreme navigator spikes (> 0.65 vox) via Huber-like damping
            nrm = float(np.linalg.norm(raw_step))
            if nrm > 0.65:
                raw_step = raw_step * (0.65 / nrm)
            # Mild EWMA toward previous estimate + dampened increment
            cand = 0.85 * (delta_hat[t - 1] + raw_step) + 0.15 * delta_nav[t]
            delta_hat[t] = np.clip(cand, -2.0, 2.0)

        # 2. Nominal Bloch spin history using delta_hat[t, 2] and b = 0
        d_z = delta_hat[t, 2]
        a_q = _interp1d_clamped(flip[:, t], q_idx - d_z)
        R_q = 100.0 * np.log((m_state * np.sin(a_q)) / (m0 * np.sin(a0)))
        m_state = 1.0 - E_q + E_q * m_state * np.cos(a_q)
        S_t = _interp1d_clamped(R_q, q_idx + d_z)  # (W,)

        # 3. Coupled motion B0 field psi = b0_motion @ delta_hat[t] (no residual eta)
        psi_t = b0_motion @ delta_hat[t]
        w_t = np.einsum("rdhw,r->dhw", b0_basis, psi_t)
        dw_dj = np.gradient(w_t, axis=1)

        t_prev = max(t - 1, 0)
        # Predict prior drift & F at frame t for Huber weighting
        c_prev_vec = c_hat[:, t_prev] if t > 0 else np.zeros(K)
        for e in range(E):
            ye = y_np[e, :, :, :, t]
            ok = np.isfinite(ye)
            if not np.any(ok):
                continue
            J_et = np.clip(1.0 + pe_scale[e] * dw_dj, 0.15, 5.0)
            px = ii + delta_hat[t, 0]
            py = jj + delta_hat[t, 1] + pe_scale[e] * w_t
            pz = zz + delta_hat[t, 2]
            Se_A0 = _trilinear(anat, px, py, pz)

            # Nominal leakage l with h = 0
            l_et = 0.35 / (1.0 + np.exp(-mix[e, t]))
            D0 = J_et * np.exp((Se_A0 + S_t[None, None, :]) / 100.0)
            D0_p = D0[:, j_p[:, None], z_p[None, :]]
            Y0 = (1.0 - l_et) * D0 + l_et * D0_p
            C0 = 100.0 * np.log(np.maximum(Y0, 1e-12)) - anat
            w_self = (1.0 - l_et) * D0 / np.maximum(Y0, 1e-12)
            w_part = 1.0 - w_self

            # Warped spatial maps
            W_maps = np.zeros((K, D, H, W), dtype=np.float64)
            for k in range(K):
                W_maps[k] = _trilinear(maps[k], px, py, pz)
            W_maps[:M] *= te_r[e]
            W_maps_p = W_maps[:, :, j_p[:, None], z_p[None, :]]
            W_mix = (w_self[None, ...] * W_maps + w_part[None, ...] * W_maps_p).reshape(K, V_vox)

            # Receiver drift design matrix for echo e at frame t: J_dim * P_dim columns
            # Column (j, p) is coil[j, v] * drift[p, t]
            D_et = (coil_flat[:, None, :] * drift[None, :, t : t + 1]).reshape(J_dim * P_dim, V_vox)
            g_sl = slice(e * J_dim * P_dim, (e + 1) * J_dim * P_dim)

            ok_f = ok.ravel()
            res_raw = (ye - C0).ravel()[ok_f]
            # Per-voxel Huber weight using previous prediction
            pred_init = (D_et[:, ok_f].T @ g_hat[g_sl]) + (W_mix[:, ok_f].T @ c_prev_vec)
            err_init = np.abs(res_raw - pred_init)
            huber_c = 2.5 * sd[e]
            w_hub = np.where(err_init <= huber_c, 1.0, huber_c / np.maximum(err_init, 1e-9))
            iv = w_hub / (sd[e] ** 2)

            Dm = D_et[:, ok_f]
            Wm = W_mix[:, ok_f]
            wt_m = wt_flat[ok_f]

            # Accumulate normal equations for [g_sl, c_cur, c_prv]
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

        # Solve causal posterior for [G, c[:, 0..t]]
        nt = t + 1
        dim = G_dim + nt * K
        P_tot = P_obs[:dim, :dim].copy()
        # Standard normal prior on G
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
    (ws / "strong_baseline_solver.py").write_text(helper)
    body = """        import numpy as np
        from strong_baseline_solver import solve_strong_competent
        y_np = y.detach().cpu().numpy()
        out = solve_strong_competent(y_np, packet)
        d2, h2, w2 = self.grid_size
        t = y.size(-1)
        out_p = out.reshape(2, d2, 2, h2, 2, w2, 2, t).transpose(0, 1, 3, 5, 7, 2, 4, 6).reshape(2, d2, h2, w2, t, 8)
        return torch.from_numpy(np.ascontiguousarray(out_p, dtype=np.float64))
"""
    (ws / "volume.py").write_text(PREFIX + body)


def make_ctrl5_r1_winning_2frame_lag(ws: Path):
    """Archived Round-1 winning strategy: 2-frame fixed-lag smoother (peeks t+1, t+2) without Round-2 spin history/pre-log leakage."""
    body = """        import numpy as np
        d, h, w, t = map(int, packet['shape'])
        maps = np.asarray(packet['maps'], dtype=np.float64)
        K = maps.shape[0]
        M = int(packet['split'])
        te_r = np.asarray(packet['te'], dtype=np.float64) / 30.0
        sd = np.asarray(packet['sd'], dtype=np.float64)
        tr = float(packet['tr'])
        amp = np.asarray(packet['amp'], dtype=np.float64)
        tau = np.asarray(packet['tau'], dtype=np.float64)
        design = np.asarray(packet['design'], dtype=np.float64)
        y_np = y.detach().cpu().numpy()
        U_b = maps[:M].reshape(M, -1)
        U_n = maps[M:].reshape(K - M, -1)
        idx = np.arange(t, dtype=np.float64)
        dt = (idx[:, None] - idx[None, :]) * tr
        Sigma_c = np.zeros((K, t, t), dtype=np.float64)
        for k in range(K):
            Sigma_c[k] = design[k] @ design[k].T + (amp[k] ** 2) * (np.exp(-0.5 * (dt / tau[k]) ** 2) + 0.0001 * np.eye(t))
        P_obs = np.zeros((K * t, K * t), dtype=np.float64)
        b_obs = np.zeros(K * t, dtype=np.float64)
        for ti in range(t):
            sl = slice(ti * K, (ti + 1) * K)
            for e in range(3):
                ye = y_np[e, :, :, :, ti].ravel()
                ok = np.isfinite(ye)
                if not np.any(ok):
                    continue
                H_e = np.vstack([te_r[e] * U_b[:, ok], U_n[:, ok]])
                iv = 1.0 / (sd[e] ** 2)
                P_obs[sl, sl] += iv * (H_e @ H_e.T)
                b_obs[sl] += iv * (H_e @ ye[ok])
        # 2-frame fixed-lag smoother (Round-1 winning paradigm: uses frames 0..min(ti+2, t-1))
        c_hat = np.zeros((K, t), dtype=np.float64)
        for ti in range(t):
            end_t = min(ti + 3, t)
            dim = end_t * K
            P_tot = P_obs[:dim, :dim].copy()
            for k in range(K):
                inv_S = np.linalg.inv(Sigma_c[k, :end_t, :end_t])
                ik = np.arange(end_t) * K + k
                P_tot[np.ix_(ik, ik)] += inv_S
            sol = np.linalg.solve(P_tot, b_obs[:dim])
            c_hat[:, ti] = sol[ti * K : (ti + 1) * K]
        B = np.einsum('mt,mdhw->dhwt', c_hat[:M], maps[:M])
        N = np.einsum('nt,ndhw->dhwt', c_hat[M:], maps[M:])
        out = np.stack([B, N], axis=0)
        d2, h2, w2 = self.grid_size
        out_p = out.reshape(2, d2, 2, h2, 2, w2, 2, t).transpose(0, 1, 3, 5, 7, 2, 4, 6).reshape(2, d2, h2, w2, t, 8)
        return torch.from_numpy(np.ascontiguousarray(out_p, dtype=np.float64))
"""
    (ws / "volume.py").write_text(PREFIX + body)


CONTROLS = [
    ("ctrl1_nop", make_ctrl1_nop),
    ("ctrl2_standalone_bypass", make_ctrl2_standalone_bypass),
    ("ctrl3_decoupled_static", make_ctrl3_decoupled_static),
    ("ctrl4_strong_competent_baseline", make_ctrl4_strong_competent_baseline),
    ("ctrl5_r1_winning_2frame_lag", make_ctrl5_r1_winning_2frame_lag),
]


def run_control(name, builder):
    cdir = OUT_ROOT / name
    ws = cdir / "workspace"
    logs = cdir / "logs"
    if cdir.exists():
        shutil.rmtree(cdir)
    shutil.copytree(ENV_DIR, ws)
    logs.mkdir(parents=True, exist_ok=True)
    builder(ws)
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
    print(f"=== {name} === rc={proc.returncode} reward={reward} counts={res.get('counts')} elapsed={res.get('elapsed_sec')}s", flush=True)
    if res.get("families"):
        failed_fams = [k for k, v in res["families"].items() if not v["passed"]]
        print(f"  failed_families ({len(failed_fams)}): {failed_fams}", flush=True)
    if res.get("pooled_scores"):
        print(f"  pooled_scores: {res['pooled_scores']}", flush=True)
    return {"name": name, "reward": float(reward) if reward in ("0.0", "1.0") else -1.0, "results": res}


if __name__ == "__main__":
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    selected = sys.argv[1:] if len(sys.argv) > 1 else [c[0] for c in CONTROLS]
    summary = {}
    for name, fn in CONTROLS:
        if name in selected:
            summary[name] = run_control(name, fn)
    (OUT_ROOT / "r2_controls_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
