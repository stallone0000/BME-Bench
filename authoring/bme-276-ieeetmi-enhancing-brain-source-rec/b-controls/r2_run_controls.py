#!/usr/bin/env python3
"""Build and run Round 2 Role B independent wrong controls + archived r1_winner."""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path("/data/shared/benchmarks/bme-bench")
TASK_DIR = ROOT / "tasks/bme-276-ieeetmi-enhancing-brain-source-rec"
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
AUTH_DIR = ROOT / "authoring/bme-276-ieeetmi-enhancing-brain-source-rec"
OUT_ROOT = AUTH_DIR / "b-controls/r2"
IMAGE = "bmebench-b-bme-276-ieeetmi-enhancing-brain-source-rec:verify"

EEG_PREFIX = (ENV_DIR / "EEG_forward_model.py").read_bytes().split(b"# EDIT BELOW\n")[0] + b"# EDIT BELOW\n"
UNET_PREFIX = (ENV_DIR / "unet.py").read_bytes().split(b"# EDIT BELOW\n")[0] + b"# EDIT BELOW\n"


def write_pair(ctrl_dir: Path, eeg_suffix: str, unet_suffix: str):
    ctrl_dir.mkdir(parents=True, exist_ok=True)
    (ctrl_dir / "EEG_forward_model.py").write_bytes(EEG_PREFIX + eeg_suffix.encode("utf-8"))
    (ctrl_dir / "unet.py").write_bytes(UNET_PREFIX + unet_suffix.encode("utf-8"))


def build_controls():
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    OUT_ROOT.mkdir(parents=True)

    # Control 1: nop (exact starter files)
    nop_dir = OUT_ROOT / "nop"
    nop_dir.mkdir(parents=True)
    shutil.copy2(ENV_DIR / "EEG_forward_model.py", nop_dir / "EEG_forward_model.py")
    shutil.copy2(ENV_DIR / "unet.py", nop_dir / "unet.py")

    # Control 2: standalone-bypass (passes cloned raw inputs through condition, bypasses 2-stage conditioning)
    write_pair(
        OUT_ROOT / "standalone-bypass",
        eeg_suffix="""    def condition(self, volume, noise):
        return (volume.clone(), noise.copy())
""",
        unet_suffix="""    def forward(self, model, features):
        vol, noise = features
        out = vol * 0.5
        vec = model.volume_to_vector(out)
        norms = th.linalg.norm(vec.reshape(vec.shape[0], -1), dim=1, keepdim=True).clamp(min=1e-8)
        scale = norms.clamp(min=0.5, max=2.0) / norms
        return model.vector_to_volume(vec * scale[:, :, None])
""",
    )

    # Control 3: decoupled-static (recovers sensors from volume via P, static noise-weighted ridge with L0, ignores gain/pickup/bg/faults)
    write_pair(
        OUT_ROOT / "decoupled-static",
        eeg_suffix="""    def condition(self, volume, noise):
        vec = self.volume_to_vector(volume).to(torch.float64).cpu().numpy()
        B, N, _ = vec.shape
        P = self.forward_matrices[0]["P"].to(torch.float64).cpu().numpy()
        M = P.shape[0]
        P_mat = P.reshape(M, 3 * N)
        # Recover sensors from volume = sensors @ P_mat
        y_flat = vec.reshape(B, 3 * N)
        # P_mat is (M, 3N) with full row rank M
        G = P_mat @ P_mat.T
        sensors = np.linalg.solve(G, P_mat @ y_flat.T).T
        # Simple per-event centering (crude reference removal only)
        sensors_c = sensors - np.mean(sensors, axis=1, keepdims=True)
        return {"sensors": sensors_c, "noise": np.asarray(noise, dtype=np.float64)}
""",
        unet_suffix="""    def forward(self, model, features):
        import numpy as np
        sensors = features["sensors"]
        noise = features["noise"]
        B, M = sensors.shape
        L0 = model.fields[0].astype(np.float64).reshape(M, -1)
        N = model.xyz.shape[0]
        # Static Tikhonov ridge with nominal L0
        LLT = L0 @ L0.T
        tr = np.trace(LLT) / M
        out = np.empty((B, 3 * N), dtype=np.float64)
        for t in range(B):
            sig2 = float(np.mean(noise[t] ** 2))
            reg = max(sig2, 0.05 * tr)
            w = np.linalg.solve(LLT + reg * np.eye(M), sensors[t])
            x = L0.T @ w
            nrm = np.linalg.norm(x)
            if nrm < 0.05:
                x = x * (0.05 / max(nrm, 1e-12))
            elif nrm > 4.0:
                x = x * (4.0 / nrm)
            out[t] = x
        t_out = th.from_numpy(out.reshape(B, N, 3))
        return model.vector_to_volume(t_out)
""",
    )

    # Control 4: strong-competent-baseline
    # Genuinely competent 2-stage classical/statistical solver:
    # Stage 1: exact sensor recovery via P, reconnection split detection across {256,288,320,352,384},
    #          per-segment robust gain estimation, robust IRLS contact-fault masking,
    #          pre-amp common-mode + post-amp cable pickup subspace projection,
    #          per-train leading-PC background identification & burst thresholding/subtraction.
    # Stage 2: lambda grid selection via data-fit, Gaussian spatial smoothing prior K(w=18mm),
    #          noise- and fault-weighted MAP inverse + norm clamping.
    write_pair(
        OUT_ROOT / "strong-competent-baseline",
        eeg_suffix="""    def condition(self, volume, noise):
        vec = self.volume_to_vector(volume).to(torch.float64).cpu().numpy()
        B, N, _ = vec.shape
        P = self.forward_matrices[0]["P"].to(torch.float64).cpu().numpy()
        M = P.shape[0]
        P_mat = P.reshape(M, 3 * N)
        # Exact recovery of measured voltages from volume = sensors @ P_mat
        y_flat = vec.reshape(B, 3 * N)
        G_p = P_mat @ P_mat.T
        Y = np.linalg.solve(G_p, P_mat @ y_flat.T).T  # (B, M)
        noise_arr = np.asarray(noise, dtype=np.float64)

        # Reference channel scale from average lead field
        L_avg = 0.5 * (self.fields[0] + self.fields[1]).astype(np.float64).reshape(M, -1)
        l_scale = np.linalg.norm(L_avg, axis=1)
        l_scale = l_scale / np.mean(l_scale)

        # Estimate per-event scale s_est from noise array (median across channels ~ s * frac)
        row_scale = np.median(np.abs(Y), axis=1, keepdims=True)
        row_scale = np.maximum(row_scale, 1e-6)
        Y_norm = Y / row_scale

        # Detect reconnection split among {256, 288, 320, 352, 384}
        candidates = [256, 288, 320, 352, 384]
        best_split = 320
        best_score = -1.0
        for sp in candidates:
            s1 = np.median(np.abs(Y_norm[:sp]), axis=0)
            s2 = np.median(np.abs(Y_norm[sp:]), axis=0)
            s1 = s1 / (np.mean(s1) + 1e-12)
            s2 = s2 / (np.mean(s2) + 1e-12)
            # Also compare robust correlation structure
            c1 = np.cov(np.clip(Y_norm[:sp], -3.0, 3.0), rowvar=False)
            c2 = np.cov(np.clip(Y_norm[sp:], -3.0, 3.0), rowvar=False)
            score = np.linalg.norm(np.log(s1 + 1e-6) - np.log(s2 + 1e-6)) + 0.15 * np.linalg.norm(c1 - c2)
            if score > best_score:
                best_score = score
                best_split = sp

        # Segment-wise gain, pickup, and contact fault conditioning
        V_clean = np.empty_like(Y)
        fault_weights = np.ones((B, M), dtype=np.float64)
        g_segs = []

        for seg_idx, (a, b) in enumerate([(0, best_split), (best_split, B)]):
            Ys = Y[a:b]  # (Bs, M)
            ns = noise_arr[a:b]
            Bs = b - a
            # Robust channel gain estimate relative to lead field norm
            # Use median across trials of |Ys_tm| / median_m(|Ys_tm|)
            med_row = np.median(np.abs(Ys), axis=1, keepdims=True) + 1e-9
            ch_med = np.median(np.abs(Ys) / med_row, axis=0)
            g_est = ch_med / (l_scale + 1e-9)
            g_est = np.clip(g_est / np.mean(g_est), np.exp(-0.55), np.exp(0.55))
            g_est = g_est / np.mean(g_est)
            g_segs.append(g_est)

            # Remove gains -> approximate (V + s*beta*H + s*R*u + s*C*v*(k/g) + (noise/g)*e + fault/g)
            Z = Ys / g_est[None, :]
            # Demean per trial to remove pre-amp common-mode reference s*R*u
            Z_dem = Z - np.mean(Z, axis=1, keepdims=True)

            # Robust PCA on normalized demeaned residuals to find pickup direction k_tilde = k/g
            # Subtract projection onto top-12 lead-field subspace to isolate non-brain pickup
            U_L, _, _ = np.linalg.svd(L_avg - np.mean(L_avg, axis=0, keepdims=True), full_matrices=False)
            U_top = U_L[:, :12]
            Z_res = Z_dem - (Z_dem @ U_top) @ U_top.T
            z_sc = np.median(np.abs(Z_res), axis=1, keepdims=True) + 1e-9
            Z_clip = np.clip(Z_res / z_sc, -3.5, 3.5)
            _, _, Vt = np.linalg.svd(Z_clip, full_matrices=False)
            k_tilde = Vt[0]
            k_tilde = k_tilde - np.mean(k_tilde)
            kn = np.linalg.norm(k_tilde)
            if kn > 1e-9:
                k_tilde = k_tilde / kn

            # Robust IRLS projection removing [1, k_tilde] and detecting sparse contact faults
            ones = np.ones(M, dtype=np.float64) / np.sqrt(M)
            B_int = np.column_stack([ones, k_tilde])  # (M, 2)
            # Basis of lead field for fault detection
            U_sig = U_L[:, :20]

            for i in range(Bs):
                z_i = Z[i]
                w_i = np.ones(M, dtype=np.float64)
                for _ in range(4):
                    W_half = np.sqrt(w_i)
                    Bw = B_int * W_half[:, None]
                    zw = z_i * W_half
                    coef, *_ = np.linalg.lstsq(Bw, zw, rcond=None)
                    z_rem = z_i - B_int @ coef
                    # Project onto top-20 brain subspace to spot single-channel contact spikes
                    z_proj = U_sig @ (U_sig.T @ (z_rem * w_i))
                    r = z_rem - z_proj
                    mad = 1.4826 * np.median(np.abs(r)) + 1e-9
                    # Huber/Tukey downweighting of outliers
                    ratio = np.abs(r) / (2.5 * mad)
                    w_i = np.where(ratio <= 1.0, 1.0, 1.0 / (ratio ** 2))
                # Final clean voltage after removing [1, k_tilde] with robust weights
                W_half = np.sqrt(w_i)
                coef, *_ = np.linalg.lstsq(B_int * W_half[:, None], z_i * W_half, rcond=None)
                V_clean[a + i] = z_i - B_int @ coef
                fault_weights[a + i] = w_i

        # Per-train intermittent background removal (20 trains of 32 events)
        V_evoked = V_clean.copy()
        for tr in range(B // 32):
            a = tr * 32
            b = a + 32
            Vt_block = V_clean[a:b]  # (32, M)
            Wt_block = fault_weights[a:b]
            # Weighted / clipped matrix to estimate leading PC = background H_tr
            row_n = np.sqrt(np.mean((Vt_block ** 2) * Wt_block, axis=1, keepdims=True)) + 1e-9
            Vn = np.clip((Vt_block * np.sqrt(Wt_block)) / row_n, -3.5, 3.5)
            _, sv, Vh = np.linalg.svd(Vn, full_matrices=False)
            h_dir = Vh[0]
            h_dir = h_dir / (np.linalg.norm(h_dir) + 1e-12)

            # Score each trial's alignment with h_dir
            proj = np.sum(Vt_block * Wt_block * h_dir[None, :], axis=1) / (np.sum(Wt_block * (h_dir[None, :] ** 2), axis=1) + 1e-12)
            # Energy ratio along h_dir
            tot_e = np.sum(Wt_block * (Vt_block ** 2), axis=1) + 1e-12
            par_e = (proj ** 2) * np.sum(Wt_block * (h_dir[None, :] ** 2), axis=1)
            frac_e = par_e / tot_e
            # Classical threshold: top 20 trials or frac_e > 0.35 -> subtract h_dir component
            thresh = np.quantile(frac_e, 12.0 / 32.0)
            for i in range(32):
                if frac_e[i] >= thresh:
                    V_evoked[a + i] = Vt_block[i] - proj[i] * h_dir

        return {
            "V_evoked": V_evoked,
            "fault_weights": fault_weights,
            "noise_eff": noise_arr / np.vstack([np.repeat(g_segs[0][None, :], best_split, axis=0),
                                                np.repeat(g_segs[1][None, :], B - best_split, axis=0)]),
            "split": best_split,
        }
""",
        unet_suffix="""    def forward(self, model, features):
        import numpy as np
        V = features["V_evoked"]
        fw = features["fault_weights"]
        noise_eff = features["noise_eff"]
        B, M = V.shape
        xyz = model.xyz.astype(np.float64)
        N = xyz.shape[0]
        F0 = model.fields[0].astype(np.float64).reshape(M, 3 * N)
        F1 = model.fields[1].astype(np.float64).reshape(M, 3 * N)

        # Build Gaussian spatial prior covariance C_h on voxels (w = 18 mm)
        diff = xyz[:, None, :] - xyz[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        K = np.exp(-dist2 / (2.0 * 18.0 * 18.0))
        # Normalize rows
        K = K / np.linalg.norm(K, axis=1, keepdims=True)
        C_vox = K @ K.T  # (N, N)

        # Select lambda in [0, 1] via subspace fit on high-weight channels
        best_lam = 0.5
        best_res = float("inf")
        sub_idx = np.arange(0, B, 4)
        V_sub = V[sub_idx]
        W_sub = fw[sub_idx]
        for lam in np.linspace(0.0, 1.0, 11):
            L = (1.0 - lam) * F0 + lam * F1
            L3 = L.reshape(M, N, 3)
            # Gram matrix G_L = L C_x L^T
            LC = np.einsum("mic,ij->mjc", L3, C_vox)
            G_L = np.einsum("mjc,njc->mn", LC, L3)
            tr_g = np.trace(G_L) / M
            # Evaluate GCV-like residual
            reg = 0.03 * tr_g
            inv_G = np.linalg.inv(G_L + reg * np.eye(M))
            # Predicted sensor field on clean subset
            pred = (G_L @ (inv_G @ V_sub.T)).T
            res = float(np.mean(W_sub * ((V_sub - pred) ** 2)))
            if res < best_res:
                best_res = res
                best_lam = float(lam)

        L = (1.0 - best_lam) * F0 + best_lam * F1
        L3 = L.reshape(M, N, 3)
        LC = np.einsum("mic,ij->mjc", L3, C_vox)  # (M, N, 3)
        G_L = np.einsum("mjc,njc->mn", LC, L3)
        LC_flat = LC.reshape(M, 3 * N)
        tr_g = np.trace(G_L) / M

        # Solve noise- & fault-weighted MAP inverse per event
        X_hat = np.empty((B, N, 3), dtype=np.float64)
        for t in range(B):
            # Effective noise variance per channel, inflated on faulted channels
            sig2 = (noise_eff[t] ** 2) / np.maximum(fw[t], 1e-4)
            # Scale prior variance to match event signal energy
            v_e = float(np.mean(fw[t] * (V[t] ** 2)))
            alpha = max(v_e / max(tr_g, 1e-12), 1e-6)
            A_mat = alpha * G_L + np.diag(sig2 + 0.015 * alpha * tr_g)
            w = np.linalg.solve(A_mat, V[t])
            x = (alpha * (LC_flat.T @ w)).reshape(N, 3)
            nrm = float(np.linalg.norm(x))
            if nrm < 0.05:
                x = x * (0.05 / max(nrm, 1e-12))
            elif nrm > 4.0:
                x = x * (4.0 / nrm)
            X_hat[t] = x

        return model.vector_to_volume(th.from_numpy(X_hat))
""",
    )

    # Control 5: archived r1_winner
    r1_dir = OUT_ROOT / "r1-winner"
    r1_dir.mkdir(parents=True)
    shutil.copy2(AUTH_DIR / "a-controls/r1_winner/EEG_forward_model.py", r1_dir / "EEG_forward_model.py")
    shutil.copy2(AUTH_DIR / "a-controls/r1_winner/unet.py", r1_dir / "unet.py")


def run_control(name: str) -> dict:
    ctrl_dir = OUT_ROOT / name
    log_dir = OUT_ROOT / f"logs_{name}"
    if log_dir.exists():
        shutil.rmtree(log_dir)
    log_dir.mkdir(parents=True)

    t0 = time.monotonic()
    cmd = [
        "docker", "run", "--rm", "--cpus=2", "--memory=4096m",
        "--name", f"bme276-ctrl-{name}",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{ctrl_dir / 'EEG_forward_model.py'}:/workspace/EEG_forward_model.py:ro",
        "-v", f"{ctrl_dir / 'unet.py'}:/workspace/unet.py:ro",
        "-v", f"{log_dir}:/logs/verifier",
        IMAGE,
        "bash", "/tests/test.sh",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=620)
    elapsed = round(time.monotonic() - t0, 2)
    reward = float((log_dir / "reward.txt").read_text().strip()) if (log_dir / "reward.txt").exists() else -1.0
    results = json.loads((log_dir / "results.json").read_text()) if (log_dir / "results.json").exists() else {}
    return {
        "name": name,
        "rc": proc.returncode,
        "elapsed_sec": elapsed,
        "reward": reward,
        "counts": results.get("counts"),
        "families": results.get("families"),
        "metrics": results.get("meta", {}).get("metrics"),
        "worker_wall_sec": results.get("meta", {}).get("worker_wall_sec"),
        "combined_peak_rss_mib": results.get("meta", {}).get("combined_peak_rss_mib"),
        "failed_cases": [c["name"] for c in results.get("cases", []) if not c["passed"]],
    }


def main():
    build_controls()
    summary = []
    for name in ["nop", "standalone-bypass", "decoupled-static", "strong-competent-baseline", "r1-winner"]:
        print(f"=== Running control: {name} ===", flush=True)
        res = run_control(name)
        summary.append(res)
        print(f"  reward={res['reward']} counts={res['counts']} wall={res['worker_wall_sec']}s rss={res['combined_peak_rss_mib']}MiB", flush=True)
        if res["families"]:
            f_str = ", ".join(f"{k}:{v['pass']}/{v['total']}" for k, v in res["families"].items())
            print(f"  families: {f_str}", flush=True)
        if res["metrics"]:
            p = res["metrics"]["Pooled"]
            print(
                f"  Pooled: Cur={p['Current']['value']:.4f}({p['Current']['ceiling']}) "
                f"Qui={p['Quiet']['value']:.4f}({p['Quiet']['ceiling']}) "
                f"Trp={p['Transport']['value']:.2f}({p['Transport']['ceiling']}) "
                f"Pk={p['Peak']['value']:.4f}({p['Peak']['ceiling']}) "
                f"Bst={p['Burst']['value']:.4f}({p['Burst']['ceiling']})",
                flush=True,
            )
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
