"""Run 5 independent wrong controls + fresh-seed oracle check inside Docker."""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
SOL_DIR = TASK_DIR / "solution"
IMAGE = "bmebench-b-bme-290-iclr-benchmarking-ecg-fms-a-realit:verify"

ORIG_DS = (ENV_DIR / "clinical_ts/data/time_series_dataset.py").read_bytes()
ORIG_TR = (ENV_DIR / "clinical_ts/data/time_series_dataset_transforms.py").read_bytes()
MARKER = b"        raise NotImplementedError\n"
PREF_DS = ORIG_DS[: -len(MARKER)].decode("utf-8")
PREF_TR = ORIG_TR[: -len(MARKER)].decode("utf-8")

# Control 3: Decoupled / Naive (ridge LS + moving median + linear interp)
C3_TR = PREF_TR + """        import numpy as np
        from scipy.linalg import solve_banded
        from scipy.signal import medfilt

        n = len(leads)
        field = self.field
        V = np.zeros((n, 3), dtype=np.float64)
        good = np.zeros(n, dtype=bool)
        obs = np.isfinite(leads)
        eye3 = np.eye(3, dtype=np.float64)
        for i in range(n):
            idx = np.flatnonzero(obs[i])
            if idx.size == 0:
                continue
            Fi = field[idx]
            G = Fi.T @ Fi
            eigs = np.linalg.eigvalsh(G)
            reg = 0.25 if eigs[0] < 0.15 else 1e-2
            if eigs[0] >= 0.15:
                good[i] = True
            V[i] = np.linalg.solve(G + reg * eye3, Fi.T @ leads[i, idx])
        t = np.arange(n, dtype=np.float64)
        if good.sum() >= 2:
            for j in range(3):
                V[~good, j] = np.interp(t[~good], t[good], V[good, j])
        B = np.column_stack([medfilt(V[:, j], kernel_size=81) for j in range(3)])
        lam = 2e4
        ab = np.zeros((5, n), dtype=np.float64)
        d0 = np.full(n, 6.0); d0[0] = d0[-1] = 1.0; d0[1] = d0[-2] = 5.0
        d1 = np.full(n - 1, -4.0); d1[0] = d1[-1] = -2.0
        ab[2, :] = 1.0 + lam * d0
        ab[1, 1:] = lam * d1; ab[3, :-1] = lam * d1
        ab[0, 2:] = lam; ab[4, :-2] = lam
        B = solve_banded((2, 2), ab, B, overwrite_ab=True, overwrite_b=True)
        return np.clip(V, -8.0, 8.0), np.clip(B, -8.0, 8.0)
"""

C3_DS = PREF_DS + """        import numpy as np
        return np.clip(apparent - baseline, -8.0, 8.0)
"""

# Control 4: Strong Competent Classical Baseline (Huber-IRLS + TP/PR spline + 40Hz notch + phase-adaptive LP)
C4_TR = PREF_TR + """        import numpy as np
        from scipy.linalg import solve_banded

        n = len(leads)
        field = self.field
        triggers = self.triggers
        V = np.zeros((n, 3), dtype=np.float64)
        conf = np.zeros(n, dtype=np.float64)
        obs = np.isfinite(leads)
        eye3 = np.eye(3, dtype=np.float64)
        for i in range(n):
            idx = np.flatnonzero(obs[i])
            if idx.size == 0:
                continue
            Fi = field[idx]
            yi = leads[i, idx]
            G = Fi.T @ Fi
            eigs = np.linalg.eigvalsh(G)
            if eigs[0] < 0.15:
                reg = 0.25
                conf[i] = 0.0 if eigs[0] < 0.05 else 0.3
            else:
                reg = 1e-3
                conf[i] = 1.0
            v = np.linalg.solve(G + reg * eye3, Fi.T @ yi)
            if idx.size >= 5:
                for _ in range(4):
                    res = yi - Fi @ v
                    mad = np.median(np.abs(res)) + 1e-4
                    delta = max(2.0 * 1.4826 * mad, 0.045)
                    w = np.where(np.abs(res) <= delta, 1.0, delta / np.abs(res))
                    Fw = Fi * w[:, None]
                    v = np.linalg.solve(Fw.T @ Fi + reg * eye3, Fw.T @ yi)
            V[i] = v

        t = np.arange(n, dtype=np.float64)
        good = conf > 0.5
        if good.sum() >= 2:
            for j in range(3):
                V[~good, j] = np.interp(t[~good], t[good], V[good, j])

        iso = np.ones(n, dtype=bool)
        for r in triggers:
            iso[max(0, int(r) - 19) : min(n, int(r) + 45)] = False
        pr = np.zeros(n, dtype=bool)
        for r in triggers:
            lo, hi = max(0, int(r) - 8), max(0, int(r) - 5)
            if hi > lo:
                pr[lo:hi] = True
        w_base = np.where(iso & good, 1.0, 0.0)
        if w_base.sum() < 50:
            w_base = np.where((iso | pr) & good, 1.0, 0.0)
        w_base += 1e-4

        lam = 6e3
        ab = np.zeros((5, n), dtype=np.float64)
        d0 = np.full(n, 6.0); d0[0] = d0[-1] = 1.0; d0[1] = d0[-2] = 5.0
        d1 = np.full(n - 1, -4.0); d1[0] = d1[-1] = -2.0
        ab[2, :] = w_base + lam * d0
        ab[1, 1:] = lam * d1; ab[3, :-1] = lam * d1
        ab[0, 2:] = lam; ab[4, :-2] = lam
        B = solve_banded((2, 2), ab, w_base[:, None] * V, overwrite_ab=True, overwrite_b=True)
        return np.clip(V, -8.0, 8.0), np.clip(B, -8.0, 8.0)
"""

C4_DS = PREF_DS + """        import numpy as np
        from scipy.signal import iirnotch, filtfilt, butter, sosfiltfilt

        n = len(apparent)
        H = apparent - baseline
        b40, a40 = iirnotch(40.0, 18.0, fs=100.0)
        H_clean = filtfilt(b40, a40, H, axis=0)
        sos_lp = butter(4, 18.0, btype="lowpass", fs=100.0, output="sos")
        H_lp = sosfiltfilt(sos_lp, H_clean, axis=0)
        qrs_mask = np.zeros(n, dtype=bool)
        for r in triggers:
            qrs_mask[max(0, int(r) - 8) : min(n, int(r) + 9)] = True
        H_out = np.where(qrs_mask[:, None], H_clean, H_lp)
        return np.clip(H_out, -8.0, 8.0)
"""

# Control 5: Strong Beat-Template + Spline + Cauchy-IRLS Baseline
# (Realistic strong 30-50 turn agent baseline: robust 3D IRLS -> iterative baseline spline +
#  beat-aligned median template with ectopic detection -> blended reconstruction + lead-space refinement)
C5_TR = PREF_TR + """        import numpy as np
        from scipy.linalg import solve_banded

        n = len(leads)
        h = self.field
        r = self.triggers
        valid = np.isfinite(leads)
        z = np.nan_to_num(leads)
        w = valid.astype(float)
        hh = (h[:, :, None] * h[:, None, :]).reshape(12, 9)
        for scale in (0.16, 0.08, 0.055, None):
            normal = (w @ hh).reshape(-1, 3, 3)
            rhs = (w * z) @ h
            raw = np.linalg.solve(normal + np.eye(3) * 0.008, rhs[..., None])[..., 0]
            if scale is not None:
                res = z - raw @ h.T
                w = valid / (1.0 + (res / scale) ** 2)

        info = np.linalg.eigvalsh(normal)[:, 0]
        good = (valid.sum(axis=1) >= 4) & (info >= 0.13)

        # Iterative spline baseline + beat template separation
        def smooth_spline(y, wt, lam=8e3):
            ab = np.zeros((5, n), dtype=np.float64)
            d0 = np.full(n, 6.0); d0[0] = d0[-1] = 1.0; d0[1] = d0[-2] = 5.0
            d1 = np.full(n - 1, -4.0); d1[0] = d1[-1] = -2.0
            ab[2, :] = wt + lam * d0
            ab[1, 1:] = lam * d1; ab[3, :-1] = lam * d1
            ab[0, 2:] = lam; ab[4, :-2] = lam
            return solve_banded((2, 2), ab, wt[:, None] * y, overwrite_ab=True, overwrite_b=True)

        iso = np.ones(n, dtype=bool)
        for ri in r:
            iso[max(0, int(ri) - 20) : min(n, int(ri) + 46)] = False
        pr = np.zeros(n, dtype=bool)
        for ri in r:
            lo, hi = max(0, int(ri) - 9), max(0, int(ri) - 5)
            if hi > lo:
                pr[lo:hi] = True
        w_iso = np.where(iso & good, 1.0, 0.0)
        if w_iso.sum() < 40:
            w_iso = np.where((iso | pr) & good, 1.0, 0.0)
        B = smooth_spline(raw, w_iso + 1e-4, lam=8e3)

        # Detect ectopic beats
        out = np.zeros(len(r), dtype=bool)
        cands = np.flatnonzero(r >= 9)
        if len(cands) >= 3:
            pks = r[cands]
            usable = cands[good[pks] & good[pks - 9]]
            if len(usable) >= 3:
                vec = raw[r[usable]] - raw[r[usable] - 9]
                out[usable] = np.linalg.norm(vec - np.median(vec, axis=0), axis=1) > 0.50

        # Build median beat template on normal beats & refine baseline
        phase = np.arange(-24, 48)
        for _ in range(2):
            hc = raw - B
            tmpl = np.zeros((len(phase), 3), dtype=np.float64)
            norm_idx = np.flatnonzero(~out)
            if len(norm_idx) > 0:
                for pi, ph in enumerate(phase):
                    idx = r[norm_idx] + ph
                    ok = (idx >= 0) & (idx < n)
                    idx = idx[ok]
                    idx = idx[good[idx]]
                    if len(idx) > 0:
                        tmpl[pi] = np.median(hc[idx], axis=0)
            # Reconstruct additive template signal
            C_tmpl = np.zeros((n, 3), dtype=np.float64)
            for bi in norm_idx:
                idx = r[bi] + phase
                ok = (idx >= 0) & (idx < n)
                C_tmpl[idx[ok]] += tmpl[ok]
            # Re-estimate baseline on all good samples away from ectopic beats
            ect_mask = np.zeros(n, dtype=bool)
            for bi in np.flatnonzero(out):
                ect_mask[max(0, int(r[bi]) - 15) : min(n, int(r[bi]) + 45)] = True
            w_b = np.where(good & (~ect_mask), 1.0, 0.0) + 1e-4
            B = smooth_spline(raw - C_tmpl, w_b, lam=1.2e4)

        # Apparent = C_tmpl + B for normal beats, smoothed raw for ectopic/unobserved
        hc = raw - B
        C_est = C_tmpl.copy()
        for bi in np.flatnonzero(out):
            lo, hi = max(0, int(r[bi]) - 14), min(n, int(r[bi]) + 46)
            seg_good = good[lo:hi]
            if seg_good.sum() >= 2:
                tt = np.arange(lo, hi, dtype=np.float64)
                for j in range(3):
                    C_est[lo:hi, j] = np.interp(tt, tt[seg_good], hc[lo:hi, j][seg_good])
        # Blend small residual innovation on good samples (misses beat-to-beat T alternans without GP!)
        resid = np.where(good[:, None], hc - C_est, 0.0)
        resid_sm = smooth_spline(resid, np.where(good, 1.0, 0.0) + 1e-4, lam=80.0)
        apparent = B + C_est + 0.35 * resid_sm
        return np.clip(apparent, -8.0, 8.0), np.clip(B, -8.0, 8.0)
"""

C5_DS = PREF_DS + """        import numpy as np
        valid = np.isfinite(leads)
        z = np.nan_to_num(leads)
        v = apparent.copy()
        hh = (field[:, :, None] * field[:, None, :]).reshape(12, 9)
        dist = np.min(np.abs(np.arange(len(z))[:, None] - triggers), axis=1)
        prec = 45.0 - 35.0 * np.exp(-0.5 * (dist / 3.5) ** 2)
        for cutoff in (0.10, 0.07):
            res = z - v @ field.T
            w = valid / (1.0 + (res / cutoff) ** 2)
            normal = (w @ hh).reshape(-1, 3, 3)
            rhs = (w * z) @ field + prec[:, None] * apparent
            v = np.linalg.solve(normal + prec[:, None, None] * np.eye(3), rhs[..., None])[..., 0]
        return np.clip(v - baseline, -8.0, 8.0)
"""

BYPASS_PIPELINE = """import numpy as np
def check(x):
    return x
def restore(leads, field, triggers):
    return np.zeros((1000, 3), dtype=np.float64), np.zeros((1000, 3), dtype=np.float64)
"""

ORACLE_TR = PREF_TR + (SOL_DIR / "vector.inc").read_text()
ORACLE_DS = PREF_DS + (SOL_DIR / "beats.inc").read_text()


def run_control(name: str, overrides: dict, extra_tests_override: dict = None):
    tmp = Path(tempfile.mkdtemp(prefix=f"bctrl_{name}_"))
    try:
        logs = tmp / "logs"
        logs.mkdir()
        tests_mount = TESTS_DIR
        if extra_tests_override:
            tests_copy = tmp / "tests_copy"
            shutil.copytree(TESTS_DIR, tests_copy)
            for rel, content in extra_tests_override.items():
                (tests_copy / rel).write_text(content)
            tests_mount = tests_copy

        mounts = [
            "-v", f"{tests_mount}:/tests:ro",
            "-v", f"{logs}:/logs/verifier:rw",
        ]
        for rel, content in overrides.items():
            f = tmp / rel.replace("/", "__")
            f.write_text(content)
            mounts.extend(["-v", f"{f}:/workspace/{rel}:ro"])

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
        subprocess.run(cmd, check=True)
        reward = float((logs / "reward.txt").read_text().strip())
        res = json.loads((logs / "results.json").read_text())
        return reward, res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    controls = [
        ("C1_nop", {}, None),
        ("C2_standalone_bypass", {"pipeline.py": BYPASS_PIPELINE}, None),
        (
            "C3_decoupled_naive",
            {
                "clinical_ts/data/time_series_dataset_transforms.py": C3_TR,
                "clinical_ts/data/time_series_dataset.py": C3_DS,
            },
            None,
        ),
        (
            "C4_strong_competent_baseline",
            {
                "clinical_ts/data/time_series_dataset_transforms.py": C4_TR,
                "clinical_ts/data/time_series_dataset.py": C4_DS,
            },
            None,
        ),
        (
            "C5_beat_template_strong_baseline",
            {
                "clinical_ts/data/time_series_dataset_transforms.py": C5_TR,
                "clinical_ts/data/time_series_dataset.py": C5_DS,
            },
            None,
        ),
        (
            "ORACLE_fresh_unseen_seed_20270519",
            {
                "clinical_ts/data/time_series_dataset_transforms.py": ORACLE_TR,
                "clinical_ts/data/time_series_dataset.py": ORACLE_DS,
            },
            {
                "phantom.py": (TESTS_DIR / "phantom.py").read_text().replace(
                    "master_seed=20261231", "master_seed=20270519"
                )
            },
        ),
    ]
    out_summary = {}
    for name, ov, t_ov in controls:
        reward, res = run_control(name, ov, t_ov)
        cnt = res["counts"]
        m = res.get("metrics", {})
        print(f"=== {name}: reward={reward:.1f}, pass={cnt['pass']}/{cnt['total']}, fail={cnt['fail']} ===")
        if "pooled" in m and m["pooled"]:
            print("  pooled:", {k: round(v, 5) for k, v in m["pooled"].items()})
            print("  worst :", {k: round(v, 5) for k, v in m["worst_regime"].items()})
            print("  elapsed_sec:", m.get("elapsed_sec"), "rss_mib:", m.get("combined_rss_mib"))
        else:
            print("  aborted:", m.get("aborted"))
        out_summary[name] = {"reward": reward, "counts": cnt, "metrics": m}

    out_path = Path(__file__).with_name("wrong_controls_results_v2.json")
    out_path.write_text(json.dumps(out_summary, indent=2) + "\n")
    print(f"\nSaved summary to {out_path}")


if __name__ == "__main__":
    main()
