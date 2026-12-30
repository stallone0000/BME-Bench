"""Reproducible counterexample & 4-bug repair check for Role A's solution/recover.py.

Demonstrates that Role A's shipped solution/recover.py fails the contract-compliant
independent verifier due to 4 concrete contract violations, and that fixing ONLY those
4 violations immediately achieves reward=1.0 (69/69 checks) with wide margins across all
12 regimes and 5 pooled axes.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

BASE = Path("/data/shared/benchmarks/bme-bench")
TASK = BASE / "tasks/bme-197-npjdigitalme-actitect-a-generaliza"
ENV_DIR = TASK / "environment"
SOL_DIR = TASK / "solution"
TESTS_DIR = TASK / "tests"
IMAGE = "bmebench-b-bme-197-npjdigitalme-actitect-a-generaliza:verify"

REPAIRED_CANCEL = '''def cancel(wrist, bed):
    # Contract-compliant repair of 4 defects in shipped solution/recover.py:
    # (1) high-pass design with same filter as target (bed can span 0.8-20 Hz)
    # (2) delay = 16 (lags 0..15 = 150 ms per CONTRACT.md)
    # (3) wider contact-strength gain bounds [0.10, 4.0] with unit-mean normalization
    # (4) wider smooth window (160) + linear interpolation across quiet anchors so gain
    #     does not collapse to 1.0 mid-bout for bouts longer than 3.84 s.
    n = len(wrist)
    gravity = smooth(wrist, 13)
    up = gravity / np.maximum(np.linalg.norm(gravity, axis=1, keepdims=True), .4)
    delay = 16
    refs = np.lib.stride_tricks.sliding_window_view(np.pad(bed, (delay - 1, 0)), delay)
    design = (refs[:, :, None] * np.c_[np.ones(n), up][:, None, :]).reshape(n, -1)
    high = butter(3, 1.55, fs=100, btype='highpass', output='sos')
    target = sosfiltfilt(high, wrist, axis=0)
    design_hp = sosfiltfilt(high, design, axis=0)
    sample = np.arange(0, n, 3)
    z = design_hp[sample]
    reg = .001 * np.eye(z.shape[1])
    weight = np.ones(len(sample))
    gain = np.ones(n)
    t_idx = np.arange(n, dtype=np.float64)
    for i in range(6):
        h = z * gain[sample, None]
        wt = h.T * weight
        coeff = np.linalg.solve(wt @ h + reg, wt @ target[sample])
        ref_hp = design_hp @ coeff
        residual = target - ref_hp * gain[:, None]
        scale = [.055, .031, .024, .020, .018, .018][i]
        trust = 1 / (1 + (residual**2).sum(1) / scale**2)
        weight = trust[sample]
        quiet = smooth(trust, 12)
        w = trust * np.minimum(1, (quiet / .44)**4)
        cross = smooth(w * (ref_hp * target).sum(1), 160)
        power = smooth(w * (ref_hp * ref_hp).sum(1), 160)
        valid = power > 1e-5
        if np.any(valid):
            g_raw = np.clip(cross[valid] / power[valid], 0.10, 4.0)
            gain = np.interp(t_idx, t_idx[valid], g_raw)
        else:
            gain = np.ones(n)
        gain /= max(float(np.mean(gain)), 1e-6)
    ref = design @ coeff
    return wrist - ref * gain[:, None]
'''


def main() -> int:
    out_path = Path(__file__).resolve().parent / "results" / "repaired_oracle.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="bctrl_repaired_") as tmp:
        tmp_p = Path(tmp)
        ws = tmp_p / "workspace"
        logs = tmp_p / "logs"
        logs.mkdir()
        shutil.copytree(ENV_DIR, ws)

        # Apply Role A's solve.sh logic, replacing only cancel() in recover.py
        cal_text = (ws / "wrist" / "calibration.py").read_text().split("def calibrate(")[0]
        cal_text += (SOL_DIR / "sphere.py").read_text()
        (ws / "wrist" / "calibration.py").write_text(cal_text)

        res_text = (ws / "wrist" / "resampling.py").read_text().split("def restore(")[0]
        rec_text = (SOL_DIR / "recover.py").read_text()
        before_cancel = rec_text.split("def cancel(")[0]
        after_cancel = "def restore(" + rec_text.split("def restore(")[1]
        res_text += before_cancel + REPAIRED_CANCEL + "\n\n" + after_cancel
        (ws / "wrist" / "resampling.py").write_text(res_text)

        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{ws}:/workspace",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{logs}:/logs/verifier",
            IMAGE,
            "/tests/test.sh",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=420)
        reward = (logs / "reward.txt").read_text().strip()
        results = json.loads((logs / "results.json").read_text())
        out_path.write_text(json.dumps({"reward": reward, "results": results, "rc": res.returncode}, indent=2))
        print(f"Repaired oracle: reward={reward} counts={results['counts']} wall={results['summary']['wall_sec']}s rss={results['summary']['total_rss_mib']}MiB")
        print("Pooled:", {k: round(v, 4) for k, v in results["pooled"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
