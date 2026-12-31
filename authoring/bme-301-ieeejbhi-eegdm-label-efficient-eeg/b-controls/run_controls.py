#!/usr/bin/env python3
"""Run 4 independent wrong controls against /tests/test.sh inside Docker."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-301-ieeejbhi-eegdm-label-efficient-eeg")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
OUT_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-301-ieeejbhi-eegdm-label-efficient-eeg/b-controls")
IMAGE = "bmebench-b-bme-301-ieeejbhi-eegdm-label-efficient-eeg:verify"

CLASSIFIER_PREFIX = (ENV_DIR / "model/classifier.py").read_text(encoding="utf-8")
MARKER = "    # Downstream extension"
CLASSIFIER_PREFIX = CLASSIFIER_PREFIX[: CLASSIFIER_PREFIX.index(MARKER) + len(MARKER)] + "\n"

# ---------------------------------------------------------------------------
# Control 2: standalone-bypass (compilable bypass ignoring upstream token physics)
# ---------------------------------------------------------------------------
BYPASS_CLF = CLASSIFIER_PREFIX + """    def fuse(self, tokens, maps, prototype):
        # Bypass: ignores actual SSM/encoder physics, passes tiny scalar summary
        return np.asarray(tokens.mean(axis=(1, 3, 4, 5)), dtype=np.float32)
"""
BYPASS_DEC = """import numpy as np

def reconstruct(features, maps, prototype):
    B = int(features.shape[0])
    out = np.zeros((B, 2, 1000), dtype=np.float32)
    # Emit a fixed tiny prototype blip scaled by token mean deviation
    for b in range(B):
        scale = float(np.clip((features[b].mean() - 0.5) * 40.0, -40.0, 40.0))
        out[b, 0, 200:301] = scale * prototype[0]
        out[b, 1, 500:601] = scale * prototype[1]
    return out
"""

# ---------------------------------------------------------------------------
# Control 3: decoupled-naive (linear 50Hz pool mean decode + pinv(maps) + bandpass)
# ---------------------------------------------------------------------------
NAIVE_CLF = CLASSIFIER_PREFIX + """    _DEC_CACHE = None

    def _fit_linear_pool_decoder(self):
        if LatentActivityReducer._DEC_CACHE is not None:
            return LatentActivityReducer._DEC_CACHE
        from encoder import Encoder
        enc = Encoder()
        rng = np.random.default_rng(12345)
        # Generate 16 synthetic smooth random epochs (single linear 50 Hz map per lead)
        t = np.arange(1000, dtype=np.float64) / 200.0
        freqs = np.fft.rfftfreq(1000, d=1.0 / 200.0)
        sh = np.where((freqs >= 0.5) & (freqs <= 40.0), 1.0 / np.maximum(freqs, 1.0) ** 0.7, 0.0)
        uv = np.zeros((16, 8, 1000), dtype=np.float32)
        for b in range(16):
            sp = (rng.standard_normal((8, len(freqs))) + 1j * rng.standard_normal((8, len(freqs)))) * sh[None, :]
            sp[:, 0] = 0
            sp[:, -1] = sp[:, -1].real
            x = np.fft.irfft(sp, n=1000, axis=-1)
            x = x / (np.std(x, axis=-1, keepdims=True) + 1e-8) * rng.uniform(15.0, 65.0, size=(8, 1))
            uv[b] = np.clip(x, -220.0, 220.0).astype(np.float32)
        tok = enc(uv)  # (16, 3, 250, 2, 8, 8)
        # Fit per-lead Ridge from pool mean (24 features) -> pool mean voltage
        uv_pool = uv.reshape(16, 8, 250, 4).mean(axis=-1)  # (16, 8, 250)
        W_list = []
        b_list = []
        for c in range(8):
            X = tok[:, :, :, 0, c, :].transpose(0, 2, 1, 3).reshape(-1, 24).astype(np.float64)
            y = uv_pool[:, c, :].reshape(-1).astype(np.float64)
            Xm = X.mean(axis=0)
            ym = y.mean()
            Xc = X - Xm
            yc = y - ym
            A = Xc.T @ Xc + 1e-2 * np.eye(24)
            w = np.linalg.solve(A, Xc.T @ yc)
            W_list.append(w)
            b_list.append(ym - Xm @ w)
        LatentActivityReducer._DEC_CACHE = (np.stack(W_list, axis=0), np.array(b_list))
        return LatentActivityReducer._DEC_CACHE

    def fuse(self, tokens, maps, prototype):
        W, b = self._fit_linear_pool_decoder()
        B = tokens.shape[0]
        # Linear decode at 50 Hz (pool rate) -> linear interp to 200 Hz
        uv_50 = np.zeros((B, 8, 250), dtype=np.float64)
        for c in range(8):
            X = tokens[:, :, :, 0, c, :].transpose(0, 2, 1, 3).reshape(B * 250, 24).astype(np.float64)
            uv_50[:, c, :] = (X @ W[c] + b[c]).reshape(B, 250)
        xp = np.arange(250) * 4.0 + 1.5
        xq = np.arange(1000, dtype=np.float64)
        uv_200 = np.zeros((B, 8, 1000), dtype=np.float64)
        for i in range(B):
            for c in range(8):
                uv_200[i, c] = np.interp(xq, xp, uv_50[i, c])
        # Static pseudoinverse unmixing
        pinv_m = np.linalg.pinv(maps)
        src = np.einsum("sc,bct->bst", pinv_m, uv_200)
        return src.astype(np.float32)
"""
NAIVE_DEC = """import numpy as np

def reconstruct(features, maps, prototype):
    # Simple static bandpass + soft threshold
    x = np.asarray(features, dtype=np.float64)
    freqs = np.fft.rfftfreq(1000, d=1.0 / 200.0)
    bp = ((freqs >= 1.5) & (freqs <= 35.0)).astype(np.float64)
    xf = np.fft.irfft(np.fft.rfft(x, axis=-1) * bp[None, None, :], n=1000, axis=-1)
    # Soft threshold at 12 uV
    out = np.sign(xf) * np.maximum(np.abs(xf) - 12.0, 0.0)
    return np.clip(out, -125.0, 125.0).astype(np.float32)
"""

# ---------------------------------------------------------------------------
# Control 4: strong-competent-baseline
#   - High-accuracy multi-tap (5-pool window, 240 features/lead) sub-pool Ridge
#     inverter trained on realistic synthetic EEG + spikes + companded amplitudes
#     using the frozen Encoder (predicts all 4 sub-pool samples at 200 Hz!)
#   - Standard regularized spatial unmixing (LCMV / ridge-whitened spatial filter
#     using nominal maps and batch covariance, WITHOUT lead-drift calibration,
#     contact-loss reweighting, or single-lead jump/recurring-ECG separation)
#   - Matched-filter / Wiener-like prototype template gating + soft shrinkage
# ---------------------------------------------------------------------------
STRONG_CLF = CLASSIFIER_PREFIX + """    _STRONG_CACHE = None

    def _fit_subpool_inverter(self):
        if LatentActivityReducer._STRONG_CACHE is not None:
            return LatentActivityReducer._STRONG_CACHE
        from encoder import Encoder
        enc = Encoder()
        rng = np.random.default_rng(202601)
        t = np.arange(1000, dtype=np.float64) / 200.0
        freqs = np.fft.rfftfreq(1000, d=1.0 / 200.0)
        sh = np.where((freqs >= 0.4) & (freqs <= 65.0), 1.0 / np.maximum(freqs, 0.8) ** 0.9, 0.0)
        # 48 diverse training epochs covering colored EEG, sharp spikes, and large >100uV transients
        N_TR = 48
        uv = np.zeros((N_TR, 8, 1000), dtype=np.float32)
        for b in range(N_TR):
            sp = (rng.standard_normal((8, len(freqs))) + 1j * rng.standard_normal((8, len(freqs)))) * sh[None, :]
            sp[:, 0] = 0.0
            sp[:, -1] = sp[:, -1].real
            x = np.fft.irfft(sp, n=1000, axis=-1)
            x = x / (np.std(x, axis=-1, keepdims=True) + 1e-8) * rng.uniform(6.0, 28.0, size=(8, 1))
            # Add sharp spike-and-slow-wave transients + blinks
            for c in range(8):
                for _ in range(int(rng.integers(2, 6))):
                    t0 = float(rng.uniform(0.15, 4.75))
                    amp = float(rng.uniform(25.0, 145.0)) * float(rng.choice([-1.0, 1.0]))
                    sig = float(rng.uniform(0.010, 0.060))
                    x[c] += amp * np.exp(-0.5 * ((t - t0) / sig) ** 2)
            uv[b] = np.clip(x, -230.0, 230.0).astype(np.float32)

        tok = enc(uv)  # (N_TR, 3, 250, 2, 8, 8)
        # Multi-tap window: p-2, p-1, p, p+1, p+2 -> 5 * 48 = 240 features per lead -> 4 sub-pool samples
        # Pad along pool axis (edge pad)
        tok_c = tok.transpose(4, 0, 2, 1, 3, 5).reshape(8, N_TR, 250, 48).astype(np.float64)
        W_all = np.zeros((8, 240, 4), dtype=np.float64)
        b_all = np.zeros((8, 4), dtype=np.float64)
        for c in range(8):
            pad = np.pad(tok_c[c], ((0, 0), (2, 2), (0, 0)), mode="edge")
            feats = np.concatenate([pad[:, k : k + 250, :] for k in range(5)], axis=-1)  # (N_TR, 250, 240)
            X = feats.reshape(-1, 240)
            Y4 = uv[:, c, :].reshape(-1, 4).astype(np.float64)
            Xm = X.mean(axis=0)
            Ym = Y4.mean(axis=0)
            Xc = X - Xm
            Yc = Y4 - Ym
            A = Xc.T @ Xc + 0.05 * np.eye(240)
            W = np.linalg.solve(A, Xc.T @ Yc)
            W_all[c] = W
            b_all[c] = Ym - Xm @ W
        LatentActivityReducer._STRONG_CACHE = (W_all, b_all)
        return LatentActivityReducer._STRONG_CACHE

    def fuse(self, tokens, maps, prototype):
        W_all, b_all = self._fit_subpool_inverter()
        B = tokens.shape[0]
        tok_c = tokens.transpose(4, 0, 2, 1, 3, 5).reshape(8, B, 250, 48).astype(np.float64)
        uv_hat = np.zeros((B, 8, 1000), dtype=np.float64)
        for c in range(8):
            pad = np.pad(tok_c[c], ((0, 0), (2, 2), (0, 0)), mode="edge")
            feats = np.concatenate([pad[:, k : k + 250, :] for k in range(5)], axis=-1)
            Y4 = feats.reshape(-1, 240) @ W_all[c] + b_all[c]
            uv_hat[:, c, :] = Y4.reshape(B, 1000)
        return uv_hat.astype(np.float32)
"""
STRONG_DEC = """import numpy as np

def reconstruct(features, maps, prototype):
    # Strong classical spatial-temporal baseline:
    # 1) Regularized LCMV spatial beamformer using batch sensor covariance + nominal maps
    # 2) Bandpass + prototype-matched activity envelope + Wiener-style temporal gating
    uv = np.asarray(features, dtype=np.float64)  # (B, 8, 1000)
    B = uv.shape[0]
    M = np.asarray(maps, dtype=np.float64)  # (8, 2)

    # Estimate batch sensor covariance (trimmed/clipped for mild robustness)
    X_flat = np.clip(uv.transpose(1, 0, 2).reshape(8, -1), -140.0, 140.0)
    cov = (X_flat @ X_flat.T) / max(X_flat.shape[1], 1)
    # Regularized LCMV: W = C^{-1} M (M^T C^{-1} M)^{-1}
    reg = 0.08 * np.trace(cov) / 8.0 + 1.0
    C_inv = np.linalg.inv(cov + reg * np.eye(8))
    G = M.T @ C_inv @ M
    W_lcmv = np.linalg.solve(G + 1e-6 * np.eye(2), M.T @ C_inv)  # (2, 8)
    src = np.einsum("sc,bct->bst", W_lcmv, uv)  # (B, 2, 1000)

    # Spectral Wiener-like low-pass (0.5 - 38 Hz) to cut EMG
    freqs = np.fft.rfftfreq(1000, d=1.0 / 200.0)
    H = np.where(freqs >= 0.4, 1.0 / (1.0 + (freqs / 34.0) ** 4), 0.0)
    src_f = np.fft.irfft(np.fft.rfft(src, axis=-1) * H[None, None, :], n=1000, axis=-1)

    # Prototype matched filter for activity detection + smooth Wiener gating
    out = np.zeros((B, 2, 1000), dtype=np.float64)
    for s in range(2):
        p = np.asarray(prototype[s], dtype=np.float64)
        p_norm = p / (np.sum(p * p) + 1e-8)
        # Estimate robust noise sigma across batch using MAD
        med = np.median(src_f[:, s, :])
        mad = np.median(np.abs(src_f[:, s, :] - med)) / 0.6745 + 1e-6
        # Matched filter response aligned to spike center (index 32)
        p_rev = p_norm[::-1]
        for b in range(B):
            sig = src_f[b, s]
            # Cross-correlation at each lag n: sum_i sig[n + i - 32] * p_norm[i]
            padded = np.pad(sig, (32, 68), mode="constant")
            mf = np.correlate(padded, p_norm, mode="valid")  # length 1000
            # Positive mf corresponds to negative spike + positive rebound
            # Noise std of mf
            mf_sig = mad / np.sqrt(np.sum(p * p) + 1e-8)
            z = np.maximum(mf / (mf_sig + 1e-6), 0.0)
            # Dilate active region over spike+rebound support [-30..+75] around detected peaks
            # Smooth soft gate based on local max of z
            gate = np.zeros(1000, dtype=np.float64)
            # Soft peak activation
            act = np.clip((z - 3.0) / 2.5, 0.0, 1.0)
            # Convolve activation with smooth support kernel covering spike (-20..+68 samples)
            k_sup = np.exp(-0.5 * ((np.arange(-35, 85) - 18.0) / 28.0) ** 2)
            k_sup /= np.max(k_sup)
            env = np.convolve(act, k_sup, mode="full")[35 : 35 + 1000]
            gate = np.clip(env, 0.0, 1.0)
            # Wiener-style blend inside active support
            out[b, s] = sig * (gate ** 0.7)

    # Enforce output safety bounds
    out = np.clip(out, -128.0, 128.0)
    # Clamp rare sharp jumps > 64 uV/sample
    return out.astype(np.float32)
"""


def run_control(name: str, clf_src: str | None, dec_src: str | None) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"bctrl-{name}-") as td:
        td_path = Path(td)
        log_dir = td_path / "logs"
        log_dir.mkdir()

        mounts = [
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{log_dir}:/logs/verifier",
        ]
        if clf_src is not None:
            clf_file = td_path / "classifier.py"
            clf_file.write_text(clf_src, encoding="utf-8")
            mounts += ["-v", f"{clf_file}:/workspace/model/classifier.py:ro"]
        if dec_src is not None:
            dec_file = td_path / "decoder.py"
            dec_file.write_text(dec_src, encoding="utf-8")
            mounts += ["-v", f"{dec_file}:/workspace/model/decoder.py:ro"]

        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            *mounts,
            IMAGE,
            "bash", "/tests/test.sh",
        ]
        print(f"=== Running wrong control: {name} ===", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        print(proc.stdout.strip())
        if proc.stderr.strip():
            print("STDERR:", proc.stderr.strip()[:400])

        res_file = log_dir / "results.json"
        rew_file = log_dir / "reward.txt"
        res = json.loads(res_file.read_text(encoding="utf-8")) if res_file.exists() else {}
        rew = float(rew_file.read_text(encoding="utf-8").strip()) if rew_file.exists() else -1.0

        # Save artifact copy privately under authoring/b-controls/
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / f"{name}_results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return {"name": name, "reward": rew, "counts": res.get("counts"), "mean_metrics": res.get("mean_metrics"), "max_regime_metrics": res.get("max_regime_metrics")}


def main():
    controls = [
        ("ctrl1_nop", None, None),
        ("ctrl2_standalone_bypass", BYPASS_CLF, BYPASS_DEC),
        ("ctrl3_decoupled_naive", NAIVE_CLF, NAIVE_DEC),
        ("ctrl4_strong_competent_baseline", STRONG_CLF, STRONG_DEC),
    ]
    summary = []
    for name, c, d in controls:
        summary.append(run_control(name, c, d))
    print("\n=== WRONG CONTROL SUMMARY ===")
    for s in summary:
        print(json.dumps(s))
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
