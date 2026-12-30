#!/usr/bin/env python3
"""Run 4 independent wrong controls against the frozen hidden verifier in Docker."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-194-scienceadvan-ai-powered-skin-spect")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
OUT_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-194-scienceadvan-ai-powered-skin-spect/b-controls")
IMAGE = "bmebench-b-bme-194-scienceadvan-ai-powered-skin-spect:verify"


def patch_method(src: str, method_def: str, replacement_body: str) -> str:
    idx = src.index(method_def)
    line_end = src.index("\n", idx) + 1
    # Find next method or end of file (4-space indented '    def ')
    next_def = src.find("\n    def ", line_end)
    if next_def == -1:
        return src[:line_end] + replacement_body
    return src[:line_end] + replacement_body + src[next_def + 1 :]


# --- Control 3: Decoupled / Naive (witness-only G, ignores b[x], persistence, PSF, motion) ---
CTRL3_EST_GAIN = """\
        \"\"\"Witness-only illumination estimate ignoring specimen pickoff bias.\"\"\"
        modes = self.optics["modes"]
        witness = self.optics["witness"]
        lw = np.median(np.log(np.maximum(witness, 1e-12)), axis=0)
        theta, _, _, _ = np.linalg.lstsq(modes, lw.T, rcond=None)
        log_g = (modes @ theta).T
        return np.clip(np.exp(log_g), 0.4, 2.5).astype(np.float64)

"""

CTRL3_RECOVER = """\
        \"\"\"Naive per-pixel log-linear recovery ignoring persistence, PSF, and motion.\"\"\"
        H = mixed.shape[0] // 2
        W = mixed.shape[1]
        basis = path.optics["basis"]
        times = path.optics["times"]
        L0 = -np.log(np.clip(mixed[:H], 1e-3, 1.5))
        L1 = -np.log(np.clip(mixed[H:], 1e-3, 1.5))
        A = np.zeros((H, W, 5), dtype=np.float64)
        E = np.zeros((H, W, 5), dtype=np.float64)
        b_diff = basis[:, 3] - basis[:, 2]
        for x in range(W):
            t0, t1 = float(times[0, x]), float(times[1, x])
            X = np.zeros((200, 6), dtype=np.float64)
            X[:100, :5] = basis
            X[:100, 5] = t0 * b_diff
            X[100:, :5] = basis
            X[100:, 5] = t1 * b_diff
            pinv = np.linalg.pinv(X)
            rhs = np.concatenate([L0[:, x, :], L1[:, x, :]], axis=1)
            sol = rhs @ pinv.T
            D = np.maximum(sol[:, 5], 0.0)
            A[:, x, :] = sol[:, :5]
            E[:, x, :] = sol[:, :5]
            E[:, x, 2] -= D
            E[:, x, 3] += D
        A = np.clip(A, 0.0, 1.0)
        E = np.clip(E, 0.0, 1.0)
        for ch in (0, 1, 4):
            avg = 0.5 * (A[..., ch] + E[..., ch])
            A[..., ch] = avg
            E[..., ch] = avg
        Ht = np.clip(0.5 * ((A[..., 2] + A[..., 3]) + (E[..., 2] + E[..., 3])), 0.1, 1.0)
        A2 = np.clip(A[..., 2], 0.0, Ht)
        E2 = np.clip(E[..., 2], 0.0, Ht)
        bad = E2 > A2
        if np.any(bad):
            mid = 0.5 * (A2[bad] + E2[bad])
            A2[bad] = mid
            E2[bad] = mid
        A[..., 2] = A2
        A[..., 3] = Ht - A2
        E[..., 2] = E2
        E[..., 3] = Ht - E2
        return np.concatenate([A, E], axis=0)

"""


# --- Control 4: Strong Competent Baseline (bug-free 2-step classical solver) ---
CTRL4_HELPER = """\
import numpy as np
from scipy.ndimage import median_filter


def unpersist_direct(C, retention, turn):
    H = C.shape[0] // 2
    W = C.shape[1]
    r = retention[None, :]
    omr = 1.0 - r
    F = np.empty_like(C)
    F[0:H, 0, :] = C[0:H, 0, :] / omr
    for x in range(1, W):
        F[0:H, x, :] = (C[0:H, x, :] - r * C[0:H, x - 1, :]) / omr
    F[H:, W - 1, :] = (C[H:, W - 1, :] - r * turn * C[0:H, W - 1, :]) / omr
    for x in range(W - 2, -1, -1):
        F[H:, x, :] = (C[H:, x, :] - r * C[H:, x + 1, :]) / omr
    return F


def build_psf_matrix(psf_k):
    W = psf_k.shape[0]
    M = np.zeros((W, W), dtype=np.float64)
    for x in range(W):
        for j in range(5):
            src = min(max(x + j - 2, 0), W - 1)
            M[x, src] += psf_k[x, j]
    return M


def clean_C_and_F(path):
    raw = path.raw.astype(np.float64)
    dark = path.calibration.dark_image.astype(np.float64)
    sd = path.optics["sd"]
    ret = path.optics["retention"]
    turn = float(path.optics["turn"])
    C = raw - dark
    C_med = median_filter(C, size=(3, 1, 1), mode="nearest")
    bad = (raw >= 1022.5) | (raw <= 0.5) | (np.abs(C - C_med) > 6.0 * sd[None, None, :])
    C_clean = np.where(bad, C_med, C)
    F_est = unpersist_direct(C_clean, ret, turn)
    return F_est


def estimate_gain_ctrl4(path):
    opt = path.optics
    modes = opt["modes"]
    basis = opt["basis"]
    witness = opt["witness"]
    ref = float(opt["ref"])
    white = path.calibration.white_image.astype(np.float64)

    # 1. Bandwise median across 3 strips + IRLS Huber onto modes
    lw = np.log(np.maximum(witness, 1e-12))
    med_w = np.median(lw, axis=0)
    W = med_w.shape[0]
    log_Gw = np.empty((W, 100), dtype=np.float64)
    for x in range(W):
        y = med_w[x]
        th, _, _, _ = np.linalg.lstsq(modes, y, rcond=None)
        for _ in range(4):
            r = y - modes @ th
            w = 1.0 / np.maximum(np.abs(r) / (2.5 * ref), 1.0)
            MtW = modes.T * w[None, :]
            th = np.linalg.solve(MtW @ modes + 1e-12 * np.eye(5), MtW @ y)
        log_Gw[x] = modes @ th

    # 2. Direct unpersistence -> orth(basis) projection for pickoff bias b[x]
    F_est = clean_C_and_F(path)
    path._ctrl4_F = F_est
    Q, _ = np.linalg.qr(basis)
    m4 = modes[:, 4]
    m4_orth = m4 - Q @ (Q.T @ m4)
    denom = float(m4_orth @ m4_orth)
    ratio = np.clip(F_est / np.maximum(white * np.exp(log_Gw)[None], 1e-6), 1e-4, 2.0)
    proj = np.einsum("yxk,k->yx", np.log(ratio), m4_orth) / denom
    b_est = -np.median(proj, axis=0)
    return np.clip(np.exp(log_Gw - b_est[:, None] * m4[None, :]), 0.4, 2.5).astype(np.float64)


def recover_ctrl4(path, mixed, gain):
    opt = path.optics
    H = mixed.shape[0] // 2
    W = mixed.shape[1]
    white = path.calibration.white_image.astype(np.float64)
    basis = opt["basis"]
    psf, back_psf = opt["psf"], opt["back_psf"]
    times, track, track_sd = opt["times"], opt["track"], float(opt["track_sd"])
    sd = opt["sd"]

    F_est = getattr(path, "_ctrl4_F", None)
    if F_est is None:
        F_est = clean_C_and_F(path)

    # Tikhonov PSF deconvolution
    Y = F_est / np.maximum(white * gain[None], 1e-6)
    U0 = np.empty((H, W, 100), dtype=np.float64)
    U1 = np.empty((H, W, 100), dtype=np.float64)
    I_W = np.eye(W)
    for k in range(100):
        M0 = build_psf_matrix(psf[:, :, k])
        M1 = build_psf_matrix(back_psf[:, :, k])
        U0[:, :, k] = np.linalg.solve(M0.T @ M0 + 3e-3 * I_W, M0.T @ Y[:H, :, k].T).T
        U1[:, :, k] = np.linalg.solve(M1.T @ M1 + 3e-3 * I_W, M1.T @ Y[H:, :, k].T).T

    # 1D alignment of U1 against U0 on stationary subspace with tracker prior
    v_oxy = basis[:, 3] - basis[:, 2]
    v_oxy = v_oxy / np.linalg.norm(v_oxy)
    L0 = -np.log(np.clip(U0, 1e-3, 1.5))
    L1 = -np.log(np.clip(U1, 1e-3, 1.5))
    L0_s = L0 - np.einsum("yxk,k->yx", L0, v_oxy)[..., None] * v_oxy[None, None, :]
    L1_s = L1 - np.einsum("yxk,k->yx", L1, v_oxy)[..., None] * v_oxy[None, None, :]
    ys = np.arange(H, dtype=np.float64)
    grid = np.linspace(-3.5, 3.5, 141)
    d_est = np.empty(W, dtype=np.float64)
    for x in range(W):
        best_d, best_v = float(track[x]), np.inf
        for cand in grid:
            yg = np.clip(ys + cand, 0.0, H - 1.0)
            j0 = np.floor(yg).astype(np.int64)
            j1 = np.minimum(j0 + 1, H - 1)
            a = (yg - j0)[:, None]
            pred = (1.0 - a) * L0_s[j0, x] + a * L0_s[j1, x]
            val = float(np.sum((pred - L1_s[:, x]) ** 2)) + 2.0 * ((cand - track[x]) / max(track_sd, 0.1)) ** 2
            if val < best_v:
                best_v, best_d = val, cand
        d_est[x] = best_d

    y_back = np.clip(ys[:, None] - d_est[None, :], 0.0, H - 1.0)
    y0 = np.floor(y_back).astype(np.int64)
    y1 = np.minimum(y0 + 1, H - 1)
    al = (y_back - y0)[..., None]
    xi = np.arange(W, dtype=np.int64)[None, :]
    I1_est = (1.0 - al) * U1[y0, xi, :] + al * U1[y1, xi, :]
    L1_nat = -np.log(np.clip(I1_est, 1e-3, 1.5))

    A = np.zeros((H, W, 5), dtype=np.float64)
    E = np.zeros((H, W, 5), dtype=np.float64)
    b_diff = basis[:, 3] - basis[:, 2]
    for x in range(W):
        t0, t1 = float(times[0, x]), float(times[1, x])
        X_mat = np.zeros((200, 6), dtype=np.float64)
        X_mat[:100, :5] = basis
        X_mat[:100, 5] = t0 * b_diff
        X_mat[100:, :5] = basis
        X_mat[100:, 5] = t1 * b_diff
        for y in range(H):
            w0 = (white[y, x] * gain[x] * np.clip(U0[y, x], 0.02, 1.5) / sd) ** 2
            w1 = (white[H + y, x] * gain[x] * np.clip(I1_est[y, x], 0.02, 1.5) / sd) ** 2
            w_all = np.concatenate([w0, w1])
            rhs = np.concatenate([L0[y, x], L1_nat[y, x]])
            XtW = X_mat.T * w_all[None, :]
            sol = np.linalg.solve(XtW @ X_mat + 1e-10 * np.eye(6), XtW @ rhs)
            if sol[5] < 0.0:
                XtW5 = X_mat[:, :5].T * w_all[None, :]
                sol5 = np.linalg.solve(XtW5 @ X_mat[:, :5] + 1e-10 * np.eye(5), XtW5 @ rhs)
                sol = np.concatenate([sol5, [0.0]])
            A[y, x] = sol[:5]
            E[y, x] = sol[:5]
            E[y, x, 2] -= sol[5]
            E[y, x, 3] += sol[5]

    A = np.clip(A, 0.0, 1.0)
    E = np.clip(E, 0.0, 1.0)
    for ch in (0, 1, 4):
        avg = 0.5 * (A[..., ch] + E[..., ch])
        A[..., ch] = avg
        E[..., ch] = avg
    Ht = np.clip(0.5 * ((A[..., 2] + A[..., 3]) + (E[..., 2] + E[..., 3])), 0.1, 1.0)
    A2 = np.clip(A[..., 2], 0.0, Ht)
    E2 = np.clip(E[..., 2], 0.0, Ht)
    bad = E2 > A2
    if np.any(bad):
        mid = 0.5 * (A2[bad] + E2[bad])
        A2[bad] = mid
        E2[bad] = mid
    A[..., 2] = A2
    A[..., 3] = Ht - A2
    E[..., 2] = E2
    E[..., 3] = Ht - E2
    return np.concatenate([A, E], axis=0)
"""

CTRL4_EST_GAIN = """\
        from ctrl4_helper import estimate_gain_ctrl4
        return estimate_gain_ctrl4(self)

"""

CTRL4_RECOVER = """\
        from ctrl4_helper import recover_ctrl4
        return recover_ctrl4(path, mixed, gain)

"""

CTRL2_BYPASS_PROCESS = """\
import sys
from pathlib import Path
import numpy as np

def main(directory):
    for folder in sorted(directory.glob("sample-*")):
        shape = np.fromfile(folder / "scan.dat", dtype=">i4", count=3)
        W, H2, K = int(shape[0]), int(shape[1]), int(shape[2])
        np.ones((W, K), dtype="<f8").tofile(folder / "gain")
        np.full((H2, W, 5), 0.25, dtype="<f8").tofile(folder / "coeff")

if __name__ == "__main__":
    main(Path(sys.argv[1]))
"""


def run_control(name: str, setup_fn) -> dict:
    tmp_root = Path(tempfile.mkdtemp(prefix=f"ctrl_{name}_"))
    ws_dir = tmp_root / "workspace"
    logs_dir = tmp_root / "logs"
    logs_dir.mkdir()
    try:
        shutil.copytree(ENV_DIR, ws_dir)
        setup_fn(ws_dir)
        t0 = time.perf_counter()
        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{ws_dir}:/workspace",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{logs_dir}:/logs/verifier",
            IMAGE,
            "bash", "/tests/test.sh",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=540)
        elapsed = time.perf_counter() - t0
        reward = float((logs_dir / "reward.txt").read_text().strip())
        results = json.loads((logs_dir / "results.json").read_text())
        out_path = OUT_DIR / f"result_{name}.json"
        out_path.write_text(json.dumps(results, indent=2) + "\n")
        print(
            f"[CONTROL {name:26s}] reward={reward:.1f} "
            f"pass={results['counts']['pass']}/{results['counts']['total']} "
            f"fail={results['counts']['fail']} elapsed={elapsed:.1f}s"
        )
        if results.get("metrics", {}).get("pooled"):
            p = results["metrics"]["pooled"]
            print("   pooled:", " ".join(f"{k}={v:.5f}" for k, v in p.items()))
        return {"name": name, "reward": reward, "counts": results["counts"], "elapsed_sec": round(elapsed, 2), "metrics": results.get("metrics", {}), "families": results.get("families", {})}
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = []

    # 1. nop (untouched starter)
    summary.append(run_control("1_nop", lambda ws: None))

    # 2. standalone-bypass (modifies process.py to bypass DataPath/ParameterImages)
    def setup_ctrl2(ws: Path):
        (ws / "process.py").write_text(CTRL2_BYPASS_PROCESS, encoding="utf-8")

    summary.append(run_control("2_standalone_bypass", setup_ctrl2))

    # 3. decoupled-naive
    def setup_ctrl3(ws: Path):
        dp = (ws / "DataPath.py").read_text(encoding="utf-8")
        (ws / "DataPath.py").write_text(patch_method(dp, "def estimate_gain(self):", CTRL3_EST_GAIN), encoding="utf-8")
        rp = (ws / "run_parameter_images.py").read_text(encoding="utf-8")
        (ws / "run_parameter_images.py").write_text(patch_method(rp, "def recover(self, path, mixed, gain):", CTRL3_RECOVER), encoding="utf-8")

    summary.append(run_control("3_decoupled_naive", setup_ctrl3))

    # 4. strong-competent-baseline
    def setup_ctrl4(ws: Path):
        (ws / "ctrl4_helper.py").write_text(CTRL4_HELPER, encoding="utf-8")
        dp = (ws / "DataPath.py").read_text(encoding="utf-8")
        (ws / "DataPath.py").write_text(patch_method(dp, "def estimate_gain(self):", CTRL4_EST_GAIN), encoding="utf-8")
        rp = (ws / "run_parameter_images.py").read_text(encoding="utf-8")
        (ws / "run_parameter_images.py").write_text(patch_method(rp, "def recover(self, path, mixed, gain):", CTRL4_RECOVER), encoding="utf-8")

    summary.append(run_control("4_strong_competent_baseline", setup_ctrl4))

    (OUT_DIR / "controls_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    all_failed = all(item["reward"] == 0.0 for item in summary)
    print(f"\nALL 4 WRONG CONTROLS FAILED (reward=0.0): {all_failed}")


if __name__ == "__main__":
    main()
