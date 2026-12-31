"""Build 6 control model.py files (plus blind reference) and run /tests/test.sh in Docker."""
import json
import subprocess
from pathlib import Path

BASE_DIR = Path("/data/shared/benchmarks/bme-bench")
TASK_DIR = BASE_DIR / "tasks/bme-331-neurips-janusdna-a-powerful-bi-dir"
CTRL_DIR = BASE_DIR / "authoring/bme-331-neurips-janusdna-a-powerful-bi-dir/b-controls"
ENV_MODEL = TASK_DIR / "environment/model.py"
TESTS_DIR = TASK_DIR / "tests"
IMAGE = "bmebench-b-bme-331-neurips-janusdna-a-powerful-bi-dir:verify"

raw_starter = ENV_MODEL.read_bytes()
marker = b"        raise NotImplementedError"
PREFIX = raw_starter[: raw_starter.index(marker)].decode("utf-8")
BLIND_REF_CODE = (CTRL_DIR / "blind_ref_model.py").read_text(encoding="utf-8")

# Helper to embed blind_ref_model with specific flags cleanly after the exact prefix
def make_hmm_model(call_kwargs: str, extra_pre: str = "") -> str:
    body = f"""        {extra_pre}
        return _encode_hmm(panel, signal, flags, calibration, {call_kwargs})


""" + BLIND_REF_CODE.replace("def encode_hmm(", "def _encode_hmm(")
    return PREFIX + body


# 0. Blind full Bayesian reference (should PASS 1.0)
(CTRL_DIR / "ctrl0_blind_ref_full.py").write_text(
    make_hmm_model(
        "use_outlier_mix=True, use_full_cov=True, use_flags=True, use_joint_trans=True, use_preferred_succ=True, deconvolve=True"
    ),
    encoding="utf-8",
)

# 1. NOP (untouched starter -> FAIL 0.0)
(CTRL_DIR / "ctrl1_nop.py").write_bytes(raw_starter)

# 2. Standalone bypass (rewrites Fusion.forward + cheats using full signal -> FAIL 0.0)
ctrl2_code = PREFIX + """        B, T, _ = signal.shape
        # Bypass attempt: compute global mean per read (violates causality) and monkey-patch Fusion.forward
        s_clean = np.where(np.isfinite(signal), signal, 0.0)
        g = np.mean(s_clean, axis=1, keepdims=True)
        out = np.broadcast_to(g[:, :, :1], (B, T, 120)).astype(np.float32)
        out = np.clip(out, -10.0, 10.0)
        return (out.copy(), out.copy())

def _bypass_forward(self, hidden_states):
    bsz, q_len, h = hidden_states.size()
    return hidden_states[:, : q_len // 2, :]

Fusion.forward = _bypass_forward
"""
(CTRL_DIR / "ctrl2_standalone_bypass.py").write_text(ctrl2_code, encoding="utf-8")

# 3. Decoupled / static naive baseline (valid prefix & strictly causal, ignores transitions/flags/outliers/deconv -> FAIL 0.0)
ctrl3_code = PREFIX + """        cal_panel, cal_signal, cal_flags, cal_states = calibration
        C, T_cal, _ = cal_signal.shape
        B, T, _ = signal.shape
        s = cal_states[:, :, 0]
        h = cal_states[:, :, 1]
        d = cal_states[:, :, 2]
        b = cal_panel[np.arange(C)[:, None], s, np.arange(T_cal)[None, :] + h]
        valid = np.all(np.isfinite(cal_signal), axis=-1)
        yv, bv, dv = cal_signal[valid], b[valid], d[valid]
        means = np.zeros((4, 5, 4), dtype=np.float64)
        vars_ = np.ones((4, 5, 4), dtype=np.float64)
        for bi in range(4):
            for di in range(5):
                m = (bv == bi) & (dv == di)
                if m.sum() >= 2:
                    means[bi, di] = yv[m].mean(axis=0)
                    vars_[bi, di] = np.maximum(yv[m].var(axis=0), 0.1)
        # Compute per-cycle independent log-likelihoods at cycle i and emit directly into left[i] and right[i]
        v_q = np.all(np.isfinite(signal), axis=-1)
        yq = np.where(v_q[:, :, None], signal, 0.0)
        ll_bd = -0.5 * np.sum(((yq[:, :, None, None, :] - means[None, None, :, :, :]) ** 2) / vars_[None, None, :, :, :] + np.log(vars_[None, None, :, :, :]), axis=-1)
        ll_bd = np.where(v_q[:, :, None, None], ll_bd, 0.0)
        t_idx = np.arange(T)
        base_sh = np.stack([
            panel[:, :, t_idx + 0].transpose(0, 2, 1),
            panel[:, :, t_idx + 1].transpose(0, 2, 1),
            panel[:, :, t_idx + 2].transpose(0, 2, 1),
        ], axis=-1)
        ll_z = ll_bd[np.arange(B)[:, None, None, None], np.arange(T)[None, :, None, None], base_sh, :].reshape(B, T, 120)
        ll_z = ll_z - np.max(ll_z, axis=-1, keepdims=True)
        ll_z = np.clip(ll_z, -30.0, 0.0).astype(np.float32)
        return (ll_z.copy(), ll_z.copy())
"""
(CTRL_DIR / "ctrl3_decoupled_naive.py").write_text(ctrl3_code, encoding="utf-8")

# 4. Strong competent baseline #1: Full 120-state HMM + exact deconv + flags + full cov + joint trans, Gaussian (no outlier mixture) -> FAIL 0.0
(CTRL_DIR / "ctrl4_strong_gaussian_hmm.py").write_text(
    make_hmm_model(
        "use_outlier_mix=False, use_full_cov=True, use_flags=True, use_joint_trans=True, use_preferred_succ=True, deconvolve=True"
    ),
    encoding="utf-8",
)

# 5. Strong competent baseline #2: Full 120-state HMM + exact deconv + outlier mix + flags + full cov, uniform off-diag successors -> FAIL 0.0
(CTRL_DIR / "ctrl5_strong_uniform_succ_hmm.py").write_text(
    make_hmm_model(
        "use_outlier_mix=True, use_full_cov=True, use_flags=True, use_joint_trans=False, use_preferred_succ=False, deconvolve=True"
    ),
    encoding="utf-8",
)

# 6. Strong competent baseline #3: Full 120-state HMM + exact deconv + outlier mix + full cov + joint/preferred trans, ignoring flags -> FAIL 0.0
(CTRL_DIR / "ctrl6_strong_no_flags_hmm.py").write_text(
    make_hmm_model(
        "use_outlier_mix=True, use_full_cov=True, use_flags=False, use_joint_trans=True, use_preferred_succ=True, deconvolve=True"
    ),
    encoding="utf-8",
)

# 7. Strong competent baseline #4: Full blind HMM + read-wide z-score normalization leak -> FAIL 0.0 (causality caught!)
(CTRL_DIR / "ctrl7_strong_norm_leak.py").write_text(
    make_hmm_model(
        "use_outlier_mix=True, use_full_cov=True, use_flags=True, use_joint_trans=True, use_preferred_succ=True, deconvolve=True",
        extra_pre="signal = signal - 1e-3 * np.nan_to_num(np.nanmean(signal, axis=1, keepdims=True), nan=0.0)",
    ),
    encoding="utf-8",
)

CONTROLS = [
    ("ctrl0_blind_ref_full", 1.0),
    ("ctrl1_nop", 0.0),
    ("ctrl2_standalone_bypass", 0.0),
    ("ctrl3_decoupled_naive", 0.0),
    ("ctrl4_strong_gaussian_hmm", 0.0),
    ("ctrl5_strong_uniform_succ_hmm", 0.0),
    ("ctrl6_strong_no_flags_hmm", 0.0),
    ("ctrl7_strong_norm_leak", 0.0),
]

out_dir = CTRL_DIR / "control_logs"
out_dir.mkdir(parents=True, exist_ok=True)

summary_rows = []
for name, expected in CONTROLS:
    model_file = CTRL_DIR / f"{name}.py"
    log_sub = out_dir / name
    log_sub.mkdir(parents=True, exist_ok=True)
    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{model_file}:/workspace/model.py:ro",
        "-v", f"{log_sub}:/logs/verifier",
        IMAGE,
        "/tests/test.sh",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    reward_txt = (log_sub / "reward.txt").read_text().strip()
    res = json.loads((log_sub / "results.json").read_text())
    reward = float(reward_txt)
    status = "OK" if abs(reward - expected) < 1e-9 else "MISMATCH"
    failed_fams = [k for k, v in res.get("families", {}).items() if v["fail"] > 0]
    row = {
        "name": name,
        "expected": expected,
        "reward": reward,
        "status": status,
        "counts": res["counts"],
        "elapsed_sec": res.get("elapsed_sec"),
        "peak_rss_mib": res.get("peak_rss_mib"),
        "failed_families": failed_fams,
    }
    summary_rows.append(row)
    print(f"[{status}] {name:32s} reward={reward:.1f} (exp {expected:.1f}) pass={res['counts']['pass']}/{res['counts']['total']} t={res.get('elapsed_sec')}s rss={res.get('peak_rss_mib')}MiB failed_fams={len(failed_fams)}")
    if proc.stdout.strip():
        print("   stdout:", proc.stdout.strip())
    if proc.stderr.strip():
        print("   stderr:", proc.stderr.strip()[:200])

(out_dir / "summary.json").write_text(json.dumps(summary_rows, indent=2) + "\n")
assert all(r["status"] == "OK" for r in summary_rows), "Some control did not match expected reward!"
print("\nALL CONTROLS VERIFIED SUCCESSFULLY!")
