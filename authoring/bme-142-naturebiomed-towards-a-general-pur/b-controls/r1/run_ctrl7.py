#!/usr/bin/env python3
"""Run an ultra-strong Round 1 competent baseline (ctrl7: L=2 causal alternating joint registration+B0+drift+voxel Cauchy IRLS, without echo-frame group downweighting or navigator glitch rejection)."""
import json
import shutil
import subprocess
import time
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-142-naturebiomed-towards-a-general-pur")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
OUT_ROOT = Path("/data/shared/benchmarks/bme-bench/authoring/bme-142-naturebiomed-towards-a-general-pur/b-controls/r1")
IMAGE_TAG = "bmebench-b-bme-142-naturebiomed-towards-a-general-pur:verify"

STARTER_VOLUME = (ENV_DIR / "volume.py").read_text()
MARKER = "    def forward_decoder(self, y, packet):"
VOL_PREFIX = STARTER_VOLUME[: STARTER_VOLUME.index(MARKER) + len(MARKER)]

CTRL7_CODE = r'''
import numpy as np
import scipy.linalg
import torch


def trilinear_sample_3d(vol, px, py, pz):
    D, H, W = vol.shape
    px = np.clip(px, 0.0, D - 1.0)
    py = np.clip(py, 0.0, H - 1.0)
    pz = np.clip(pz, 0.0, W - 1.0)
    x0 = np.floor(px).astype(np.int64)
    y0 = np.floor(py).astype(np.int64)
    z0 = np.floor(pz).astype(np.int64)
    x1 = np.minimum(x0 + 1, D - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    z1 = np.minimum(z0 + 1, W - 1)
    fx = px - x0; wx0 = 1.0 - fx; wx1 = fx
    fy = py - y0; wy0 = 1.0 - fy; wy1 = fy
    fz = pz - z0; wz0 = 1.0 - fz; wz1 = fz
    return (
        wx0 * wy0 * wz0 * vol[x0, y0, z0]
        + wx0 * wy0 * wz1 * vol[x0, y0, z1]
        + wx0 * wy1 * wz0 * vol[x0, y1, z0]
        + wx0 * wy1 * wz1 * vol[x0, y1, z1]
        + wx1 * wy0 * wz0 * vol[x1, y0, z0]
        + wx1 * wy0 * wz1 * vol[x1, y0, z1]
        + wx1 * wy1 * wz0 * vol[x1, y1, z0]
        + wx1 * wy1 * wz1 * vol[x1, y1, z1]
    )


def trilinear_with_grad(vol, px, py, pz):
    val = trilinear_sample_3d(vol, px, py, pz)
    eps = 1e-4
    gx = (trilinear_sample_3d(vol, px + eps, py, pz) - trilinear_sample_3d(vol, px - eps, py, pz)) / (2.0 * eps)
    gy = (trilinear_sample_3d(vol, px, py + eps, pz) - trilinear_sample_3d(vol, px, py - eps, pz)) / (2.0 * eps)
    gz = (trilinear_sample_3d(vol, px, py, pz + eps) - trilinear_sample_3d(vol, px, py, pz - eps)) / (2.0 * eps)
    return val, gx, gy, gz


def gp_cov(nh, tr, amp, tau):
    idx = np.arange(nh, dtype=np.float64)
    dt = (idx[:, None] - idx[None, :]) * tr
    return (amp ** 2) * (np.exp(-0.5 * (dt / tau) ** 2) + 1e-4 * np.eye(nh))


def pack_patch_output(vol_mod, B_dhwt, N_dhwt):
    bt = torch.from_numpy(np.ascontiguousarray(B_dhwt, dtype=np.float64)).unsqueeze(0).unsqueeze(0)
    nt = torch.from_numpy(np.ascontiguousarray(N_dhwt, dtype=np.float64)).unsqueeze(0).unsqueeze(0)
    return torch.cat([vol_mod.patchify(bt), vol_mod.patchify(nt)], dim=0)


def reg_frame_joint(y_sub_t, anat, b0_basis, dj_b0, b0_motion, b0_amp, pe_scale, sd, d_nav_t, nav_sd, d_init, psi_init, ii, jj, zz):
    """Gauss-Newton for (delta_t, psi_t) using drift/signal-subtracted y_sub_t + L2 navigator prior (no glitch rejection, voxel Cauchy only)."""
    E, D, H, W = y_sub_t.shape
    R = b0_basis.shape[0]
    dim = 3 + R
    theta = np.concatenate([np.clip(d_init, -1.95, 1.95), psi_init.copy()])
    for _ in range(5):
        d = theta[:3]
        psi = theta[3:]
        w = np.einsum("r,rdhw->dhw", psi, b0_basis)
        djw = np.einsum("r,rdhw->dhw", psi, dj_b0)
        JTJ = np.zeros((dim, dim), dtype=np.float64)
        JTr = np.zeros(dim, dtype=np.float64)
        # Standard L2 navigator observation (no glitch rejection!)
        for c in range(3):
            iv = 1.0 / (nav_sd[c] ** 2 + 1e-6)
            JTJ[c, c] += iv
            JTr[c] += iv * (d_nav_t[c] - d[c])
        # Prior on eta = psi - b0_motion @ d
        for r in range(R):
            iv = 1.0 / (b0_amp[r] ** 2 + 1e-6)
            vec = np.zeros(dim)
            vec[:3] = -b0_motion[r]
            vec[3 + r] = 1.0
            eta_r = psi[r] - b0_motion[r] @ d
            JTJ += iv * np.outer(vec, vec)
            JTr -= iv * eta_r * vec
        for e in range(E):
            valid = np.isfinite(y_sub_t[e])
            if not np.any(valid):
                continue
            pe = pe_scale[e]
            px = ii + d[0]
            py = jj + d[1] + pe * w
            pz = zz + d[2]
            Sa, gx, gy, gz = trilinear_with_grad(anat, px, py, pz)
            Jdet = np.clip(1.0 + pe * djw, 0.1, 10.0)
            pred = (Sa - anat) + 100.0 * np.log(Jdet)
            rv = (y_sub_t[e] - pred)[valid]
            # Voxelwise Cauchy weight ONLY (no echo-frame group failure downweight)
            vw = 1.0 / (1.0 + (rv / (2.5 * sd[e])) ** 2) / (sd[e] ** 2)
            Jmat = np.empty((rv.size, dim), dtype=np.float64)
            Jmat[:, 0] = gx[valid]
            Jmat[:, 1] = gy[valid]
            Jmat[:, 2] = gz[valid]
            for r in range(R):
                Jmat[:, 3 + r] = gy[valid] * (pe * b0_basis[r][valid]) + 100.0 * (pe * dj_b0[r][valid]) / Jdet[valid]
            Jw = Jmat * vw[:, None]
            JTJ += Jmat.T @ Jw
            JTr += Jw.T @ rv
        step = np.linalg.solve(JTJ + np.eye(dim) * 1e-6, JTr)
        step[:3] = np.clip(step[:3], -0.45, 0.45)
        step[3:] = np.clip(step[3:], -0.5, 0.5)
        theta = theta + step
        theta[:3] = np.clip(theta[:3], -1.95, 1.95)
        if np.max(np.abs(step)) < 1e-4:
            break
    return theta[:3], theta[3:]


def decode_strong_L2_cauchy_no_group(vol_mod, y, packet):
    """
    Ultra-strong competent L=2 causal baseline:
    - Strictly L=2 causal
    - Joint alternating (delta, B_nav, psi, eta, a, G) with A0 + alternating PE + 100 ln J + slice timing + GP/design prior + receiver drift
    - Uses standard voxelwise Cauchy IRLS & L2 navigator fusion (WITHOUT echo-frame group failure downweighting or navigator glitch rejection).
    """
    y_np = y.numpy()
    E, D, H, W, T = y_np.shape
    maps = packet["maps"]
    K = maps.shape[0]
    M = int(packet["split"])
    te = packet["te"]
    tr = float(packet["tr"])
    timing = packet["timing"]
    delta_obs = packet["delta"]
    nav_drift = packet["nav_drift"]
    nav_sd = packet["nav_sd"]
    anat = packet["anat"]
    b0_basis = packet["b0_basis"]
    b0_motion = packet["b0_motion"]
    b0_amp = packet["b0_amp"]
    pe_scale = packet["pe_scale"]
    coil = packet["coil"]
    drift = packet["drift"]
    sd = packet["sd"]
    design = packet["design"]
    amp = packet["amp"]
    tau = packet["tau"]
    V = D * H * W
    R = b0_basis.shape[0]
    U = nav_drift.shape[0]
    J_c, P = coil.shape[0], drift.shape[0]

    ii, jj, zz = np.meshgrid(np.arange(D, dtype=np.float64), np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    wt = np.broadcast_to(timing[None, None, :], (D, H, W)).reshape(-1)
    dj_b0 = np.gradient(b0_basis, axis=2)
    coil_flat = coil.reshape(J_c, V).T

    # Strictly causal online registration + linear fixed-lag smoother (fast & strictly L=2 causal!)
    a_out = np.zeros((K, T), dtype=np.float64)
    d_est = np.zeros((T, 3), dtype=np.float64)
    psi_est = np.zeros((T, R), dtype=np.float64)
    B_nav_est = np.zeros((U, 3), dtype=np.float64)
    G_est = np.zeros((E, J_c, P), dtype=np.float64)

    # Pre-allocated causal caches (frame s only ever computed from data <= s or <= h)
    y_resid_cache = np.empty((E, V, T), dtype=np.float64)
    W_maps_cache = np.empty((E, T, V, K), dtype=np.float64)
    scale_k = np.array([[(te[e] / 30.0) if k < M else 1.0 for k in range(K)] for e in range(E)])

    def update_frame_cache(s):
        w_s = np.einsum("r,rdhw->dhw", psi_est[s], b0_basis)
        djw_s = np.einsum("r,rdhw->dhw", psi_est[s], dj_b0)
        for e in range(E):
            px = ii + d_est[s, 0]
            py = jj + d_est[s, 1] + pe_scale[e] * w_s
            pz = zz + d_est[s, 2]
            Se_A = trilinear_sample_3d(anat, px, py, pz)
            J_et = np.clip(1.0 + pe_scale[e] * djw_s, 0.1, 10.0)
            y_resid_cache[e, :, s] = (y_np[e, ..., s] - (Se_A - anat) - 100.0 * np.log(J_et)).reshape(-1)
            for k in range(K):
                W_maps_cache[e, s, :, k] = trilinear_sample_3d(maps[k], px, py, pz).reshape(-1) * scale_k[e, k]

    # Step 1: Online causal registration of each frame s as it arrives (using G_est and B_nav_est estimated strictly from <= s)
    # Plus on each horizon h, refine frames [max(0, h-2)..h] using latest drift G_est and B_nav_est!
    unique_h = sorted(set(min(t + 2, T - 1) for t in range(T)))
    sol_by_h = {}
    last_reg_s = -1
    for h in unique_h:
        nh = h + 1
        # Register newly arrived frames up to h
        for s in range(last_reg_s + 1, nh):
            y_sub = y_np[..., s].copy()
            if s > 0:
                for e in range(E):
                    y_sub[e] -= ((coil_flat @ G_est[e]) @ drift[:, s]).reshape(D, H, W)
            d_nav_s = delta_obs[s] - nav_drift[:, s] @ B_nav_est
            di = d_est[s - 1] if s > 0 else np.clip(d_nav_s, -1.95, 1.95)
            pi = psi_est[s - 1] if s > 0 else (b0_motion @ di)
            d_est[s], psi_est[s] = reg_frame_joint(
                y_sub, anat, b0_basis, dj_b0, b0_motion, b0_amp, pe_scale, sd,
                d_nav_s, nav_sd, di, pi, ii, jj, zz
            )
            update_frame_cache(s)
        last_reg_s = h

        # Update B_nav_est via L2 ridge on 0..h (no glitch rejection!)
        Nd = nav_drift[:, :nh]
        for c in range(3):
            iv = 1.0 / (nav_sd[c] ** 2 + 1e-6)
            B_nav_est[:, c] = np.linalg.solve(np.eye(U) + iv * (Nd @ Nd.T), iv * (Nd @ (delta_obs[:nh, c] - d_est[:nh, c])))

        # Solve linear fixed-lag system on 0..h with voxelwise Cauchy IRLS ONLY (no echo-frame group downweight!)
        n_a = K * nh
        n_g = E * J_c * P
        dim = n_a + n_g
        P0 = np.zeros((dim, dim), dtype=np.float64)
        for k in range(K):
            Ck = design[k, :nh, :] @ design[k, :nh, :].T + gp_cov(nh, tr, amp[k], tau[k])
            inv_C = scipy.linalg.cho_solve(scipy.linalg.cho_factor(Ck), np.eye(nh))
            P0[k * nh:(k + 1) * nh, k * nh:(k + 1) * nh] = 0.5 * (inv_C + inv_C.T)
        P0[n_a:, n_a:] = np.eye(n_g)

        obs_w = np.isfinite(y_resid_cache[:, :, :nh]).astype(np.float64)
        for it in range(4):
            A_mat = P0.copy()
            b_vec = np.zeros(dim, dtype=np.float64)
            for e in range(E):
                inv_var = 1.0 / (sd[e] ** 2)
                g_off = n_a + e * J_c * P
                for s in range(nh):
                    w_es = obs_w[e, :, s]
                    valid = w_es > 1e-8
                    if not np.any(valid):
                        continue
                    w_v = w_es[valid] * inv_var
                    y_v = y_resid_cache[e, valid, s]
                    wt_v = wt[valid]
                    Wm = W_maps_cache[e, s, valid, :]
                    D_v = (coil_flat[valid, :, None] * drift[None, :, s]).reshape(-1, J_c * P)
                    if s == 0:
                        X_loc = np.hstack([Wm, D_v])
                        idx_arr = np.array([k * nh for k in range(K)] + list(range(g_off, g_off + J_c * P)))
                    else:
                        X_loc = np.hstack([Wm * (1.0 - wt_v)[:, None], Wm * wt_v[:, None], D_v])
                        idx_arr = np.array(
                            [k * nh + s for k in range(K)]
                            + [k * nh + (s - 1) for k in range(K)]
                            + list(range(g_off, g_off + J_c * P))
                        )
                    Xw = X_loc * w_v[:, None]
                    A_mat[np.ix_(idx_arr, idx_arr)] += X_loc.T @ Xw
                    b_vec[idx_arr] += Xw.T @ y_v
            A_mat = 0.5 * (A_mat + A_mat.T)
            x = scipy.linalg.cho_solve(scipy.linalg.cho_factor(A_mat), b_vec)
            a_cur = x[:n_a].reshape(K, nh)
            G_est = x[n_a:].reshape(E, J_c, P)
            if it < 3:
                for e in range(E):
                    for s in range(nh):
                        valid = np.isfinite(y_resid_cache[e, :, s])
                        if not np.any(valid):
                            obs_w[e, :, s] = 0.0
                            continue
                        wt_v = wt[valid]
                        Wm = W_maps_cache[e, s, valid, :]
                        pred_f = Wm @ a_cur[:, 0] if s == 0 else (1.0 - wt_v) * (Wm @ a_cur[:, s]) + wt_v * (Wm @ a_cur[:, s - 1])
                        pred_d = (coil_flat[valid] @ G_est[e]) @ drift[:, s]
                        r = (y_resid_cache[e, valid, s] - pred_f - pred_d) / sd[e]
                        obs_w[e, valid, s] = 1.0 / (1.0 + (r / 2.385) ** 2)
        sol_by_h[h] = a_cur

    for t in range(T):
        a_out[:, t] = sol_by_h[min(t + 2, T - 1)][:, t]
    B = np.einsum("mt,mdhw->dhwt", a_out[:M], maps[:M])
    N = np.einsum("mt,mdhw->dhwt", a_out[M:], maps[M:])
    return pack_patch_output(vol_mod, B, N)
'''


def main():
    d7 = OUT_ROOT / "r1_ctrl7_strong_L2_cauchy_no_group"
    ws7 = d7 / "workspace"
    if ws7.exists():
        shutil.rmtree(ws7)
    shutil.copytree(ENV_DIR, ws7)
    (ws7 / "ctrl_mod.py").write_text(CTRL7_CODE)
    (ws7 / "volume.py").write_text(
        VOL_PREFIX
        + "\n        from ctrl_mod import decode_strong_L2_cauchy_no_group\n        return decode_strong_L2_cauchy_no_group(self, y, packet)\n"
    )
    logs_dir = d7 / "logs"
    if logs_dir.exists():
        shutil.rmtree(logs_dir)
    logs_dir.mkdir(parents=True)

    subprocess.run(["docker", "build", "-t", IMAGE_TAG, str(ENV_DIR)], check=True)
    try:
        t0 = time.perf_counter()
        subprocess.run(
            [
                "docker", "run", "--rm", "--cpus=2", "--memory=4g",
                "-v", f"{ws7}:/workspace",
                "-v", f"{TESTS_DIR}:/tests:ro",
                "-v", f"{logs_dir}:/logs/verifier",
                IMAGE_TAG, "bash", "/tests/test.sh",
            ],
            check=True,
            timeout=600,
        )
        dt = time.perf_counter() - t0
    finally:
        subprocess.run(["docker", "rmi", "-f", IMAGE_TAG], check=False)

    reward = float((logs_dir / "reward.txt").read_text().strip())
    res_json = json.loads((logs_dir / "results.json").read_text())
    print(f"ctrl7 reward={reward} counts={res_json['counts']} elapsed={dt:.1f}s")
    print("families:", json.dumps(res_json["families"], indent=2))
    print("pooled:", json.dumps(res_json.get("summary", {}).get("pooled"), indent=2))
    for c in res_json["cases"]:
        if not c["passed"]:
            print("  FAIL:", c["family"], c["name"], "->", c["detail"])


if __name__ == "__main__":
    main()
