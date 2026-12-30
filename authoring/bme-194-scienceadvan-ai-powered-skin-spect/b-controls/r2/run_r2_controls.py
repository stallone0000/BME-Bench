"""Round-2 Independent Wrong Controls runner for Role B verification."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-194-scienceadvan-ai-powered-skin-spect")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
AUTH_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-194-scienceadvan-ai-powered-skin-spect")
R2_DIR = AUTH_DIR / "b-controls" / "r2"
IMAGE = "bmebench-b-bme-194-scienceadvan-ai-powered-skin-spect:verify"


def write_controls() -> dict[str, Path]:
    R2_DIR.mkdir(parents=True, exist_ok=True)
    ctrls: dict[str, Path] = {}

    # Control 1: nop (untouched starter files)
    c1 = R2_DIR / "ctrl1_nop"
    c1.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ENV_DIR / "DataPath.py", c1 / "DataPath.py")
    shutil.copy2(ENV_DIR / "run_parameter_images.py", c1 / "run_parameter_images.py")
    ctrls["ctrl1_nop"] = c1

    # Control 2: standalone-bypass (alters DataPath outside estimate_gain + bypasses optics)
    c2 = R2_DIR / "ctrl2_standalone_bypass"
    c2.mkdir(parents=True, exist_ok=True)
    (c2 / "DataPath.py").write_text(
        (ENV_DIR / "DataPath.py").read_text(encoding="utf-8").replace(
            '        raise NotImplementedError',
            '        return np.ones((self.raw.shape[1], 100), dtype=np.float64)',
        ) + "\n    def _bypass_extra(self):\n        return True\n",
        encoding="utf-8",
    )
    (c2 / "run_parameter_images.py").write_text(
        (ENV_DIR / "run_parameter_images.py").read_text(encoding="utf-8").replace(
            '        raise NotImplementedError',
            '        H = path.raw.shape[0] // 2\n'
            '        W = path.raw.shape[1]\n'
            '        out = np.full((2 * H, W, 5), 0.25, dtype=np.float64)\n'
            '        return out',
        ),
        encoding="utf-8",
    )
    ctrls["ctrl2_standalone_bypass"] = c2

    # Control 3: decoupled-naive (witness-only G ignoring b[x], naive direct de-memory ignoring Z/PSF/motion/filter)
    c3 = R2_DIR / "ctrl3_decoupled_naive"
    c3.mkdir(parents=True, exist_ok=True)
    (c3 / "helper_naive.py").write_text(
        """import numpy as np

def est_gain(path):
    w = np.log(np.maximum(path.optics["witness"], 1e-12))
    med = np.median(w, axis=0)
    modes = path.optics["modes"]
    c = np.linalg.lstsq(modes, med.T, rcond=None)[0]
    G = np.exp((modes @ c).T)
    return np.clip(G, 0.4, 2.5)

def rec_params(path, mixed, gain):
    twoH, W, B = mixed.shape
    H = twoH // 2
    basis = path.optics["basis"]
    u0 = np.clip(mixed[:H], 0.02, 1.5)
    u1 = np.clip(mixed[H:], 0.02, 1.5)
    P0 = np.linalg.lstsq(basis, -np.log(u0).reshape(-1, B).T, rcond=None)[0].T.reshape(H, W, 5)
    P1 = np.linalg.lstsq(basis, -np.log(u1).reshape(-1, B).T, rcond=None)[0].T.reshape(H, W, 5)
    A0 = np.clip(0.5 * (P0[..., 0] + P1[..., 0]), 0.0, 1.0)
    A1 = np.clip(0.5 * (P0[..., 1] + P1[..., 1]), 0.0, 1.0)
    A4 = np.clip(0.5 * (P0[..., 4] + P1[..., 4]), 0.0, 1.0)
    Ht = np.clip(0.5 * (P0[..., 2] + P0[..., 3] + P1[..., 2] + P1[..., 3]), 0.1, 1.0)
    A2 = np.clip(P0[..., 2], 1e-4, Ht - 1e-4)
    E2 = np.clip(np.minimum(P1[..., 2], A2), 1e-4, A2)
    A = np.stack([A0, A1, A2, Ht - A2, A4], axis=-1)
    E = np.stack([A0, A1, E2, Ht - E2, A4], axis=-1)
    return np.clip(np.concatenate([A, E], axis=0), 0.0, 1.0)
""",
        encoding="utf-8",
    )
    (c3 / "DataPath.py").write_text(
        (ENV_DIR / "DataPath.py").read_text(encoding="utf-8").replace(
            '        raise NotImplementedError',
            '        import helper_naive\n        return helper_naive.est_gain(self)',
        ),
        encoding="utf-8",
    )
    (c3 / "run_parameter_images.py").write_text(
        (ENV_DIR / "run_parameter_images.py").read_text(encoding="utf-8").replace(
            '        raise NotImplementedError',
            '        import helper_naive\n        return helper_naive.rec_params(path, mixed, gain)',
        ),
        encoding="utf-8",
    )
    ctrls["ctrl3_decoupled_naive"] = c3

    # Control 4: strong-competent-baseline
    # Bug-free, full Round-2 2-stage decoupled physical pipeline:
    # - Cauchy IRLS witness + specimen b[x] debiasing
    # - Robust defect-cleaned sequential de-memory (C AND Z with turn & survival)
    # - Exact chromatic 5-tap PSF deconvolution (psf & back_psf)
    # - Return filter division using pilot, split-arm offset & return d/a inverse resampling using track/strain
    # - Nonlinear pixelwise deoxygenation fit enforcing exact Hb conservation + gentle TV smoothing
    # Lacks ONLY end-to-end joint coupled forward optimization of (P, G, d, a, q) through memory + PSF!
    c4 = R2_DIR / "ctrl4_strong_competent_baseline"
    c4.mkdir(parents=True, exist_ok=True)
    (c4 / "helper_strong.py").write_text(
        """import numpy as np
from scipy.ndimage import median_filter


def _fit_witness_irls(log_w, modes, ref):
    _, W, B = log_w.shape
    med = np.median(log_w, axis=0)
    c_wit = np.linalg.lstsq(modes, med.T, rcond=None)[0].T
    scale = 3.0 * ref
    for _ in range(8):
        pred = c_wit @ modes.T
        r = log_w - pred[None, :, :]
        wt = 1.0 / (1.0 + (r / scale) ** 2)
        w_sum = np.sum(wt, axis=0)
        y_bar = np.sum(wt * log_w, axis=0) / np.maximum(w_sum, 1e-12)
        for x in range(W):
            MtW = modes.T * w_sum[x][None, :]
            c_wit[x] = np.linalg.solve(MtW @ modes + 1e-12 * np.eye(5), MtW @ y_bar[x])
    return c_wit


def _clean_defects(C_obs, raw):
    twoH, W, B = C_obs.shape
    H = twoH // 2
    out = C_obs.copy()
    for n in range(2):
        blk = out[n * H : (n + 1) * H]
        rblk = raw[n * H : (n + 1) * H]
        med = median_filter(blk, size=(3, 1, 5), mode="nearest")
        bad = (rblk >= 1000.5) | (rblk <= 0.5) | (np.abs(blk - med) > 30.0)
        blk[bad] = med[bad]
    return out


def _dememory(C_clean, optics):
    twoH, W, B = C_clean.shape
    H = twoH // 2
    ret = optics["retention"]
    turn = float(optics["turn"])
    glow = optics["glow"]
    lag = float(optics["lag"])
    surv = float(optics["survival"])
    denom = np.maximum(1.0 - ret[None, :], 1e-3)

    F = np.empty((2, H, W, B), dtype=np.float64)
    C_prev = np.zeros((H, B), dtype=np.float64)
    Z_prev = np.zeros(H, dtype=np.float64)
    for x in range(W):
        Cx = C_clean[:H, x, :]
        Fx = np.clip((Cx - ret[None, :] * C_prev) / denom - Z_prev[:, None] * glow[None, :], 5.0, 1200.0)
        F[0, :, x, :] = Fx
        C_prev = ret[None, :] * C_prev + (1.0 - ret[None, :]) * (Fx + Z_prev[:, None] * glow[None, :])
        m = np.mean(Fx[:, :46], axis=1)
        Z_prev = lag * Z_prev + (1.0 - lag) * (m / (1.0 + m / 400.0))
    C_prev *= turn
    Z_prev *= surv
    for x in range(W - 1, -1, -1):
        Cx = C_clean[H:, x, :]
        Fx = np.clip((Cx - ret[None, :] * C_prev) / denom - Z_prev[:, None] * glow[None, :], 5.0, 1200.0)
        F[1, :, x, :] = Fx
        C_prev = ret[None, :] * C_prev + (1.0 - ret[None, :]) * (Fx + Z_prev[:, None] * glow[None, :])
        m = np.mean(Fx[:, :46], axis=1)
        Z_prev = lag * Z_prev + (1.0 - lag) * (m / (1.0 + m / 400.0))
    return F


def _deconv_psf(Y, K, lam=2e-3):
    H, W, B = Y.shape
    out = np.empty_like(Y)
    idx = np.arange(W)
    for k in range(B):
        M = np.zeros((W, W), dtype=np.float64)
        for j in range(5):
            M[idx, np.clip(idx + j - 2, 0, W - 1)] += K[:, j, k]
        A_mat = M.T @ M + lam * np.eye(W)
        out[:, :, k] = np.linalg.solve(A_mat, M.T @ Y[:, :, k].T).T
    return out


def _interp_1d_col(arr_col, y_src):
    H = arr_col.shape[0]
    yc = np.clip(y_src, 0.0, H - 1.0)
    i0 = np.floor(yc).astype(np.int64)
    i1 = np.minimum(i0 + 1, H - 1)
    w1 = (yc - i0)[:, None]
    return (1.0 - w1) * arr_col[i0] + w1 * arr_col[i1]


def est_gain(path):
    raw64 = np.asarray(path.raw, dtype=np.float64)
    dark64 = np.asarray(path.calibration.dark_image, dtype=np.float64)
    white64 = np.asarray(path.calibration.white_image, dtype=np.float64)
    opt = path.optics
    H = raw64.shape[0] // 2
    modes = opt["modes"]
    basis = opt["basis"]
    filt = opt["filter"]

    log_w = np.log(np.maximum(opt["witness"], 1e-12))
    c_wit = _fit_witness_irls(log_w, modes, float(opt["ref"]))

    C_clean = _clean_defects(raw64 - dark64, raw64)
    F = _dememory(C_clean, opt)

    # Debias b[x] using both outward & return F projected orthogonal to span(basis, filter)
    G_wit = np.exp(c_wit @ modes.T)
    U0 = np.clip(F[0] / np.maximum(white64[:H] * G_wit[None], 1e-6), 0.02, 2.0)
    U1 = np.clip(F[1] / np.maximum(white64[H:] * G_wit[None], 1e-6), 0.02, 2.0)
    Q_bf, _ = np.linalg.qr(np.column_stack([basis, filt]))
    m4p = modes[:, 4] - Q_bf @ (Q_bf.T @ modes[:, 4])
    n2 = float(np.dot(m4p, m4p))
    if n2 > 1e-6:
        proj0 = np.median(np.log(U0) @ m4p, axis=0) / n2
        proj1 = np.median(np.log(U1) @ m4p, axis=0) / n2
        b_est = -0.5 * (proj0 + proj1)
    else:
        b_est = np.zeros(raw64.shape[1])

    c_G = c_wit.copy()
    c_G[:, 4] -= b_est
    G = np.clip(np.exp(c_G @ modes.T), 0.4, 2.5)
    path._b_cache = (F, G)
    return G


def rec_params(path, mixed, gain):
    raw64 = np.asarray(path.raw, dtype=np.float64)
    white64 = np.asarray(path.calibration.white_image, dtype=np.float64)
    opt = path.optics
    H = raw64.shape[0] // 2
    W = raw64.shape[1]
    basis = opt["basis"]
    filt = opt["filter"]
    offset = opt["offset"]
    times = opt["times"]
    power = float(opt["power"])

    F, G = path._b_cache
    q_est = opt["pilot"]
    d_est = opt["track"]
    a_est = opt["strain"]

    # Chromatic PSF deconvolution on both sweeps
    Y0 = F[0] / np.maximum(white64[:H] * G[None], 1e-6)
    Y1 = F[1] / np.maximum(white64[H:] * (G * np.exp(q_est[:, None] * filt[None, :]))[None], 1e-6)
    U0 = np.clip(_deconv_psf(Y0, opt["psf"], 3e-3), 0.02, 1.5)
    U1 = np.clip(_deconv_psf(Y1, opt["back_psf"], 3e-3), 0.02, 1.5)

    # Inverse warp both sweeps back to native coordinates y
    y = np.arange(H, dtype=np.float64)
    I0 = np.empty_like(U0)
    I1 = np.empty_like(U1)
    for x in range(W):
        I0[:, x, :46] = U0[:, x, :46]
        I0[:, x, 46:] = _interp_1d_col(U0[:, x, 46:], y - offset[0, x])

        slope = max(1.0 + 2.0 * a_est[x] / (H - 1.0), 0.2)
        r_short = (y - d_est[x] + a_est[x]) / slope
        I1[:, x, :46] = _interp_1d_col(U1[:, x, :46], r_short)
        I1[:, x, 46:] = _interp_1d_col(U1[:, x, 46:], r_short - offset[1, x])

    # Pixelwise chromophore inversion + exact deoxygenation endpoint extrapolation
    L0 = -np.log(np.clip(I0, 0.02, 1.5))
    L1 = -np.log(np.clip(I1, 0.02, 1.5))
    P0 = np.linalg.lstsq(basis, L0.reshape(-1, 100).T, rcond=None)[0].T.reshape(H, W, 5)
    P1 = np.linalg.lstsq(basis, L1.reshape(-1, 100).T, rcond=None)[0].T.reshape(H, W, 5)

    A0 = np.clip(0.5 * (P0[..., 0] + P1[..., 0]), 0.0, 1.0)
    A1 = np.clip(0.5 * (P0[..., 1] + P1[..., 1]), 0.0, 1.0)
    A4 = np.clip(0.5 * (P0[..., 4] + P1[..., 4]), 0.0, 1.0)
    Ht = np.clip(0.5 * (P0[..., 2] + P0[..., 3] + P1[..., 2] + P1[..., 3]), 0.1, 1.0)

    O0 = np.clip(P0[..., 2], 1e-3, Ht - 1e-3)
    O1 = np.clip(P1[..., 2], 1e-3, np.minimum(O0, Ht - 1e-3))
    u0 = (times[0] ** power)[None, :]
    u1 = (times[1] ** power)[None, :]
    du = np.maximum(u1 - u0, 1e-3)
    log_ratio = np.minimum((np.log(O1) - np.log(O0)) / du, 0.0)
    log_A2 = np.log(O0) - u0 * log_ratio
    A2 = np.clip(np.exp(log_A2), 1e-4, Ht - 1e-4)
    E2 = np.clip(A2 * np.exp(log_ratio), 1e-4, A2)

    A = np.stack([A0, A1, A2, Ht - A2, A4], axis=-1)
    E = np.stack([A0, A1, E2, Ht - E2, A4], axis=-1)
    return np.clip(np.concatenate([A, E], axis=0), 0.0, 1.0)
""",
        encoding="utf-8",
    )
    (c4 / "DataPath.py").write_text(
        (ENV_DIR / "DataPath.py").read_text(encoding="utf-8").replace(
            '        raise NotImplementedError',
            '        import helper_strong\n        return helper_strong.est_gain(self)',
        ),
        encoding="utf-8",
    )
    (c4 / "run_parameter_images.py").write_text(
        (ENV_DIR / "run_parameter_images.py").read_text(encoding="utf-8").replace(
            '        raise NotImplementedError',
            '        import helper_strong\n        return helper_strong.rec_params(path, mixed, gain)',
        ),
        encoding="utf-8",
    )
    ctrls["ctrl4_strong_competent_baseline"] = c4

    # Control 5: archived Round-1 winning strategy
    ctrls["ctrl5_r1_winner"] = AUTH_DIR / "a-controls" / "r1_winner"
    return ctrls


def run_control(name: str, src_dir: Path) -> dict:
    log_dir = R2_DIR / f"logs_{name}"
    if log_dir.exists():
        shutil.rmtree(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{src_dir}:/ctrl:ro",
        "-v", f"{log_dir}:/logs/verifier",
        IMAGE,
        "bash", "-c",
        "cp /ctrl/*.py /workspace/ && /tests/test.sh",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    reward = float((log_dir / "reward.txt").read_text().strip())
    data = json.loads((log_dir / "results.json").read_text())
    return {
        "name": name,
        "docker_rc": res.returncode,
        "reward": reward,
        "counts": data["counts"],
        "families": data["families"],
        "pooled": data.get("summary", {}).get("pooled_means"),
        "regimes": data.get("summary", {}).get("regime_means"),
    }


def main():
    ctrls = write_controls()
    summary = {}
    for name, path in ctrls.items():
        print(f"=== Running {name} ===", flush=True)
        out = run_control(name, path)
        summary[name] = out
        fams = {k: f"{v['pass']}/{v['total']}" for k, v in out["families"].items()}
        print(f"  reward={out['reward']} counts={out['counts']} families={fams}", flush=True)
        if out["pooled"]:
            print("  pooled:", {k: round(v, 6) for k, v in out["pooled"].items()}, flush=True)
    (R2_DIR / "r2_controls_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
