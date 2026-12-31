"""Run 4 independent wrong controls privately against the frozen hidden verifier.

Controls (all must fail with reward == 0.0):
1. nop: untouched starter workspace.
2. standalone-bypass: bypasses upstream PulseSeries.forward transfer function (modifies prefix)
   and attempts a shortcut.
3. decoupled-static: ignores context interference, static [0.7, 3.0] Hz bandpass + median fusion
   + basic STFT HR readout.
4. strong-competent-baseline: bug-free classical full implementation (4-lag static ridge OLS
   against context + [0.45, 7.5] Hz zero-phase Butterworth bandpass + robust inverse-variance
   spatial fusion + 4s Hann STFT with parabolic peak interpolation & median smoothing).
"""

import json
import os
import shutil
import subprocess
import tempfile

TASK_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-260-iclr-physllm-harnessing-large-lang"
ENV_DIR = os.path.join(TASK_DIR, "environment")
TESTS_DIR = os.path.join(TASK_DIR, "tests")
OUT_DIR = "/data/shared/benchmarks/bme-bench/authoring/bme-260-iclr-physllm-harnessing-large-lang/b-controls"
IMAGE = "bmebench-b-bme-260-iclr-physllm-harnessing-large-lang:verify"


def _prefix(filename):
    raw = open(os.path.join(ENV_DIR, filename), "r", encoding="utf-8").read()
    marker = "# EDIT BELOW\n"
    idx = raw.index(marker) + len(marker)
    return raw[:idx]


CONTROLS = {}

# Control 1: nop (untouched starter workspace)
CONTROLS["control1_nop"] = None

# Control 2: standalone-bypass (replaces PulseSeries.forward with identity + encodes HR into high freq)
CONTROLS["control2_standalone_bypass"] = {
    "series.py": open(os.path.join(ENV_DIR, "series.py"), "r", encoding="utf-8").read().replace(
        "return combined_x", "return norm_x"
    ),
    "post_process.py": open(os.path.join(ENV_DIR, "post_process.py"), "r", encoding="utf-8").read(),
}

# Control 3: decoupled-static (ignores context, static [0.7, 3.0] Hz bandpass + median + basic STFT)
CONTROLS["control3_decoupled_static"] = {
    "series.py": _prefix("series.py") + """    @staticmethod
    def recover(regions, context):
        import scipy.signal as sig
        b, a = sig.butter(4, [0.70 / 15.0, 3.0 / 15.0], btype="band")
        f = sig.filtfilt(b, a, regions, axis=1)
        mads = np.median(np.abs(f), axis=1, keepdims=True) + 1e-6
        w = np.median(f / mads, axis=0)
        w = (w - np.mean(w)) / max(float(np.std(w, ddof=0)), 1e-12)
        w = np.clip(w, -5.99, 5.99)
        return (w - np.mean(w)) / max(float(np.std(w, ddof=0)), 1e-12)
""",
    "post_process.py": _prefix("post_process.py") + """def track(z):
    import scipy.signal as sig
    b, a = sig.butter(3, [0.70 / 15.0, 3.0 / 15.0], btype="band")
    zf = sig.filtfilt(b, a, z)
    c_idx = np.arange(90, 1111, 15)
    h = np.empty(len(c_idx), dtype=np.float64)
    win = np.hanning(180)
    freqs = np.fft.rfftfreq(2048, 1.0 / 30.0)
    mask = (freqs >= 0.72) & (freqs <= 2.80)
    f_sub = freqs[mask]
    for j, c in enumerate(c_idx):
        seg = zf[c - 90 : c + 90]
        spec = np.abs(np.fft.rfft(seg * win, n=2048))[mask]
        h[j] = f_sub[int(np.argmax(spec))] * 60.0
    h = np.clip(h, 40.0, 180.0)
    for j in range(1, len(h)):
        h[j] = np.clip(h[j], h[j - 1] - 24.0, h[j - 1] + 24.0)
    return h
""",
}

# Control 4: strong-competent-baseline (4-lag static ridge OLS + [0.45, 7.5] Hz BP + robust IVW + 4s parabolic STFT)
CONTROLS["control4_strong_competent_baseline"] = {
    "series.py": _prefix("series.py") + """    @staticmethod
    def recover(regions, context):
        import scipy.signal as sig
        N = regions.shape[1]
        b_bp, a_bp = sig.butter(4, [0.45 / 15.0, 7.5 / 15.0], btype="band")
        reg_f = sig.filtfilt(b_bp, a_bp, regions, axis=1)
        ctx_f = sig.filtfilt(b_bp, a_bp, context, axis=1)
        X = np.vstack([
            ctx_f[m] if l == 0 else np.concatenate([np.zeros(l), ctx_f[m, :-l]])
            for m in range(3)
            for l in range(4)
        ])
        B = np.linalg.solve(X @ X.T + 5.0 * np.eye(X.shape[0]), X @ reg_f.T)
        resid = reg_f - (X.T @ B).T
        mads = np.median(np.abs(resid), axis=1) + 1e-6
        ref = np.median(resid / mads[:, None], axis=0)
        gains = np.maximum(0.05, (resid @ ref) / (ref @ ref + 1e-12))
        err = resid - gains[:, None] * ref[None, :]
        var = np.median(err ** 2, axis=1) + 1e-4
        w = np.sum((gains / var)[:, None] * resid, axis=0) / np.sum(gains ** 2 / var)
        w = (w - np.mean(w)) / max(float(np.std(w, ddof=0)), 1e-12)
        w = np.clip(w, -5.99, 5.99)
        return (w - np.mean(w)) / max(float(np.std(w, ddof=0)), 1e-12)
""",
    "post_process.py": _prefix("post_process.py") + """def track(z):
    import scipy.signal as sig
    b, a = sig.butter(3, [0.65 / 15.0, 3.0 / 15.0], btype="band")
    zf = sig.filtfilt(b, a, z)
    win = np.hanning(120)
    nfft = 2048
    freqs = np.fft.rfftfreq(nfft, 1.0 / 30.0)
    mask = (freqs >= 0.72) & (freqs <= 2.80)
    f_sub = freqs[mask]
    df = f_sub[1] - f_sub[0]
    c_idx = np.arange(90, 1111, 15)
    h = np.empty(len(c_idx), dtype=np.float64)
    for j, c in enumerate(c_idx):
        seg = zf[c - 60 : c + 60]
        spec = np.abs(np.fft.rfft(seg * win, n=nfft))[mask]
        idx = int(np.argmax(spec))
        if 0 < idx < len(spec) - 1:
            y0, y1, y2 = np.log(spec[idx - 1] + 1e-12), np.log(spec[idx] + 1e-12), np.log(spec[idx + 1] + 1e-12)
            denom = y0 - 2.0 * y1 + y2
            delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)) if abs(denom) > 1e-12 else 0.0
        else:
            delta = 0.0
        h[j] = (f_sub[idx] + delta * df) * 60.0
    h = sig.medfilt(h, kernel_size=3)
    h = np.clip(h, 40.0, 180.0)
    for j in range(1, len(h)):
        h[j] = np.clip(h[j], h[j - 1] - 24.0, h[j - 1] + 24.0)
    return h
""",
}


def run_one(name, overrides):
    tmp = tempfile.mkdtemp(prefix=f"ctrl_{name}_")
    try:
        log_dir = os.path.join(tmp, "logs")
        os.makedirs(log_dir, exist_ok=True)
        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{log_dir}:/logs/verifier",
        ]
        if overrides is not None:
            for fn, content in overrides.items():
                p = os.path.join(tmp, fn)
                with open(p, "w", encoding="utf-8") as f:
                    f.write(content)
                cmd += ["-v", f"{p}:/workspace/{fn}:ro"]
        cmd += [IMAGE, "bash", "/tests/test.sh"]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        res = json.load(open(os.path.join(log_dir, "results.json"), "r", encoding="utf-8"))
        rew = open(os.path.join(log_dir, "reward.txt"), "r", encoding="utf-8").read().strip()
        # Save detailed result privately under b-controls/
        with open(os.path.join(OUT_DIR, f"{name}_results.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        c = res["counts"]
        p = res.get("metrics", {}).get("pooled", {})
        print(
            f"{name:36s} | reward={rew} | pass={c['pass']:2d}/{c['total']:2d} | fail={c['fail']:2d} | "
            f"time={res['timing_sec']['total']:5.1f}s | "
            f"wave={p.get('waveform', float('nan')):.4f} slope={p.get('slope', float('nan')):.4f} "
            f"ampl={p.get('amplitude', float('nan')):.4f} rate={p.get('rate', float('nan')):.3f} drate={p.get('rate_change', float('nan')):.3f}"
        )
        return float(rew), res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    summary = {}
    for name, overrides in CONTROLS.items():
        rew, res = run_one(name, overrides)
        summary[name] = {
            "reward": rew,
            "counts": res["counts"],
            "timing_sec": res["timing_sec"],
            "pooled": res.get("metrics", {}).get("pooled", {}),
            "worst_condition": res.get("metrics", {}).get("worst_condition", {}),
            "families": res["families"],
        }
    with open(os.path.join(OUT_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
