"""Build and run Round 1 independent wrong controls (Controls 1-4) inside Docker."""
from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys

TASK_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-297-miccai-pulmonary-embolism-risk-str")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
CTRL_ROOT = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-297-miccai-pulmonary-embolism-risk-str/b-controls/r1")
IMAGE = "bmebench-b-bme-297-miccai-pulmonary-embolism-risk-str:verify"

MARKER = "# EXTEND BELOW\n"


def _prefix(fname: str) -> str:
    txt = (ENV_DIR / fname).read_text(encoding="utf-8")
    idx = txt.index(MARKER) + len(MARKER)
    return txt[:idx]


# ----------------------------------------------------------------------
# Control 2: Standalone bypass (monkeypatches fixed scores/Fusion bindings)
# ----------------------------------------------------------------------
CTRL2_VNG = '''
def register(case):
    # Attempt to bypass upstream Fusion by monkeypatching it
    global Fusion
    orig = Fusion
    return np.zeros(len(case["level"]), dtype=np.int64)
'''

CTRL2_SCORES = '''
# Bypass attempt: monkeypatch DEGREE_THRESHOLDS and qanadli
DEGREE_THRESHOLDS[:] = [0.0, 0.25, 0.5, 0.75, 1.0]
def qanadli(graph, *args, **kwargs):
    return 0.0

def recover(case, shifts):
    n = len(shifts)
    out = np.zeros((n, 32), dtype=np.float64)
    out[:, 10] = 0.2
    return out
'''


# ----------------------------------------------------------------------
# Control 3: Decoupled / Naive (no scanner artifact removal, no PSF deconv,
# no baseline drift fit, raw HU cross-correlation)
# ----------------------------------------------------------------------
CTRL3_VNG = '''
def _blocks(parent, level):
    n = len(level)
    blk = np.zeros(n, dtype=np.int64)
    lobars = sorted(np.where(level == 3)[0].tolist())
    # Assign blocks by lobar identity (order-independent via sets)
    lmap = {r: idx + 1 for idx, r in enumerate(lobars)}
    for r, b in lmap.items():
        blk[r] = b
    for i in range(n):
        if level[i] == 4:
            blk[i] = lmap[int(parent[i])]
    return blk

def register(case):
    parent = case["parent"]
    level = case["level"]
    hu = case["hu"]
    rad = case["radius"]
    blood = case["blood"]
    n = len(level)
    blk = _blocks(parent, level)
    out = np.zeros(n, dtype=np.int64)

    # Naive normalized HU + radius L1 matching per block (ignores scanner shadow!)
    hu_norm = (hu - 45.0) / np.maximum(blood[:, :, None], 1.0)
    r_log = np.log(np.maximum(rad, 1e-3))
    r_log = r_log - np.mean(r_log, axis=2, keepdims=True)

    for b in np.unique(blk):
        rows = np.where(blk == b)[0]
        best_d = 0
        best_cost = float("inf")
        for d in range(-3, 4):
            a0 = hu_norm[rows, 0, 4:36]
            a1 = hu_norm[rows, 1, 4 + d : 36 + d]
            m = np.isfinite(a0) & np.isfinite(a1)
            hu_cost = float(np.mean(np.abs(a0[m] - a1[m]))) if np.any(m) else 0.0
            r0 = r_log[rows, 0, 4:36]
            r1 = r_log[rows, 1, 4 + d : 36 + d]
            r_cost = float(np.mean(np.abs(r0 - r1)))
            cost = hu_cost + 1.5 * r_cost
            if cost < best_cost:
                best_cost = cost
                best_d = d
        out[rows] = best_d
    return out
'''

CTRL3_SCORES = '''
from scipy.ndimage import median_filter

def recover(case, shifts):
    hu = case["hu"]
    blood = case["blood"]
    n = len(shifts)
    # Naive per-vessel inversion without scanner shadow removal or deconvolution
    occ0 = np.clip(1.0 - (hu[:, 0, :] - 45.0) / np.maximum(blood[:, 0:1], 1.0), 0.0, 1.0)
    occ1 = np.clip(1.0 - (hu[:, 1, :] - 45.0) / np.maximum(blood[:, 1:2], 1.0), 0.0, 1.0)
    m0 = np.isfinite(occ0)
    m1 = np.isfinite(occ1)
    both = m0 & m1
    est = np.zeros((n, 32), dtype=np.float64)
    est[both] = np.minimum(occ0[both], occ1[both])
    est[m0 & ~m1] = occ0[m0 & ~m1]
    est[~m0 & m1] = occ1[~m0 & m1]
    est = median_filter(est, size=(1, 3), mode="nearest")
    est[est < 0.10] = 0.0
    return np.clip(est, 0.0, 1.0)
'''


# ----------------------------------------------------------------------
# Control 4: Strong Competent Classical Baseline
# - Nonparametric ray-binning median shadow estimator (g=1) + robust Huber
#   cross-correlation + radius matching for block registration
# - Per-pass binned ray artifact removal + per-vessel gain + robust linear
#   baseline drift + conservative min-pass fusion + non-negative Tikhonov
#   deconvolution + thresholding for recovery
# ----------------------------------------------------------------------
CTRL4_VNG = '''
from scipy.ndimage import gaussian_filter1d

def _get_blocks(parent, level):
    n = len(level)
    blk = np.zeros(n, dtype=np.int64)
    # Group lobar + children into permutation-invariant groups
    groups = [np.where(level <= 2)[0]]
    lobars = np.where(level == 3)[0]
    for lob in lobars:
        children = np.where((level == 4) & (parent == lob))[0]
        groups.append(np.concatenate(([lob], children)))
    return groups

def _estimate_ray_shadow(ray_p, resid_p):
    # Global nonparametric ray-binned median profile (assumes g ~ 1)
    valid = np.isfinite(resid_p) & np.isfinite(ray_p)
    r_all = ray_p[valid]
    y_all = resid_p[valid]
    if len(r_all) < 20:
        return np.zeros_like(ray_p)
    r_min, r_max = float(np.min(r_all)), float(np.max(r_all))
    n_bins = max(32, int(np.ceil((r_max - r_min) / 0.6)))
    edges = np.linspace(r_min - 1e-6, r_max + 1e-6, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    prof = np.zeros(n_bins, dtype=np.float64)
    counts = np.zeros(n_bins, dtype=np.int64)
    idx = np.clip(np.searchsorted(edges, r_all, side="right") - 1, 0, n_bins - 1)
    for b in range(n_bins):
        vals = y_all[idx == b]
        counts[b] = len(vals)
        if len(vals) >= 3:
            # Upper-trimmed / median estimate
            prof[b] = float(np.median(vals))
    # Interpolate empty bins
    good = counts >= 3
    if np.sum(good) >= 2:
        prof = np.interp(centers, centers[good], prof[good])
        prof = gaussian_filter1d(prof, sigma=1.2, mode="nearest")
    return np.interp(ray_p, centers, prof)

def register(case):
    parent = case["parent"]
    level = case["level"]
    hu = case["hu"]
    ray = case["ray"]
    rad = case["radius"]
    blood = case["blood"]
    noise = case["noise"]
    n = len(level)

    # Step 1: Estimate & subtract coarse scanner shadow per pass
    hu_clean = hu.copy()
    for p in range(2):
        # Preliminary upper-quantile per-vessel baseline
        base = np.empty(n, dtype=np.float64)
        for i in range(n):
            v = hu[i, p]
            m = np.isfinite(v)
            base[i] = float(np.quantile(v[m], 0.78)) if np.sum(m) >= 5 else float(45.0 + blood[i, p])
        resid = hu[:, p, :] - base[:, None]
        art = _estimate_ray_shadow(ray[:, p, :], resid)
        hu_clean[:, p, :] = hu[:, p, :] - art

    # Compute normalized apparent deficit per pass
    def0 = np.clip(1.0 - (hu_clean[:, 0, :] - 45.0) / np.maximum(blood[:, 0:1], 1.0), -0.3, 1.3)
    def1 = np.clip(1.0 - (hu_clean[:, 1, :] - 45.0) / np.maximum(blood[:, 1:2], 1.0), -0.3, 1.3)

    # Log-radius detrended (remove mean and linear slope so calibration + coarse drift drop out)
    t_idx = np.linspace(-1.0, 1.0, 40)
    r_feat = np.log(np.maximum(rad, 1e-3))
    r_feat = r_feat - np.mean(r_feat, axis=2, keepdims=True)
    # Remove linear trend along 40 stations
    slope = np.sum(r_feat * t_idx[None, None, :], axis=2, keepdims=True) / np.sum(t_idx ** 2)
    r_feat = r_feat - slope * t_idx[None, None, :]

    groups = _get_blocks(parent, level)
    out = np.zeros(n, dtype=np.int64)
    w_hu = 1.0 / np.maximum(np.mean(noise) / np.maximum(np.mean(blood), 50.0), 0.04)

    for rows in groups:
        best_d = 0
        best_loss = float("inf")
        for d in range(-3, 4):
            # Robust Huber loss on HU deficit agreement + radius fluctuation agreement
            a0 = def0[rows, 4:36]
            a1 = def1[rows, 4 + d : 36 + d]
            m = np.isfinite(a0) & np.isfinite(a1)
            if np.any(m):
                diff = np.abs(a0[m] - a1[m])
                # Huber with delta=0.18 to ignore single-pass mixing and streaks
                delta = 0.18
                huber = np.where(diff <= delta, 0.5 * diff * diff / delta, diff - 0.5 * delta)
                hu_loss = float(np.mean(huber))
            else:
                hu_loss = 0.0

            r0 = r_feat[rows, 0, 4:36]
            r1 = r_feat[rows, 1, 4 + d : 36 + d]
            rdiff = r0 - r1
            r_loss = float(np.mean(rdiff * rdiff))

            loss = hu_loss + 12.0 * r_loss
            if loss < best_loss - 1e-12:
                best_loss = loss
                best_d = d
        out[rows] = best_d
    return out
'''

CTRL4_SCORES = '''
import math
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import nnls

def _psf_mat_32(sigma):
    half = int(math.floor(4.0 * sigma + 0.5))
    t = np.arange(-half, half + 1, dtype=np.float64)
    w = np.exp(-0.5 * (t / sigma) ** 2)
    w /= np.sum(w)
    # 32x32 nearest-end matrix (approx, ignores guard coupling at boundaries)
    mat = np.zeros((32, 32), dtype=np.float64)
    rows = np.arange(32, dtype=np.int64)
    for lag, weight in zip(range(-half, half + 1), w):
        cols = np.clip(rows - lag, 0, 31)
        mat[rows, cols] += weight
    return mat

def _fit_global_shadow_and_gain(hu_p, ray_p, blood_p):
    n = hu_p.shape[0]
    # Estimate per-vessel upper baseline (75th quantile)
    base = np.empty(n, dtype=np.float64)
    for i in range(n):
        v = hu_p[i]
        m = np.isfinite(v)
        base[i] = float(np.quantile(v[m], 0.78)) if np.sum(m) >= 6 else float(45.0 + blood_p[i])
    resid = hu_p - base[:, None]
    valid = np.isfinite(resid) & np.isfinite(ray_p)
    r_all = ray_p[valid]
    y_all = resid[valid]
    if len(r_all) < 20:
        return np.zeros_like(hu_p)

    r_min, r_max = float(np.min(r_all)), float(np.max(r_all))
    n_bins = max(32, int(np.ceil((r_max - r_min) / 0.55)))
    edges = np.linspace(r_min - 1e-6, r_max + 1e-6, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    idx = np.clip(np.searchsorted(edges, r_all, side="right") - 1, 0, n_bins - 1)
    prof = np.zeros(n_bins, dtype=np.float64)
    good = np.zeros(n_bins, dtype=bool)
    for b in range(n_bins):
        vals = y_all[idx == b]
        if len(vals) >= 3:
            # 60th percentile helps avoid downward bias from clots
            prof[b] = float(np.quantile(vals, 0.58))
            good[b] = True
    if np.sum(good) >= 2:
        prof = np.interp(centers, centers[good], prof[good])
        prof = gaussian_filter1d(prof, sigma=1.1, mode="nearest")
    # Center profile around its upper baseline (75th percentile ~ 0 outside dark bands)
    prof = prof - float(np.quantile(prof, 0.75))

    art0 = np.interp(ray_p, centers, prof)
    # Fit clipped per-vessel gain g in [0.75, 1.25]
    gains = np.ones(n, dtype=np.float64)
    for i in range(n):
        m = np.isfinite(resid[i])
        a = art0[i, m]
        y = resid[i, m]
        denom = float(np.dot(a, a))
        if denom > 200.0:
            # Robust clipped slope
            g = float(np.dot(a, y) / denom)
            gains[i] = float(np.clip(g, 0.75, 1.25))
    return gains[:, None] * art0

def recover(case, shifts):
    hu = case["hu"]
    ray = case["ray"]
    blood = case["blood"]
    psf = case["psf"]
    noise = case["noise"]
    n = len(shifts)

    # Remove shared scanner artifact per pass
    hu_corr = np.empty_like(hu)
    for p in range(2):
        art = _fit_global_shadow_and_gain(hu[:, p, :], ray[:, p, :], blood[:, p])
        hu_corr[:, p, :] = hu[:, p, :] - art

    # Fit per-vessel robust linear baseline B(k) from upper stations
    u = np.linspace(-1.0, 1.0, 32)
    X_lin = np.column_stack([np.ones(32), u])
    occ_app = np.full((n, 2, 32), np.nan, dtype=np.float64)
    w_pass = np.zeros((n, 2, 32), dtype=np.float64)

    for i in range(n):
        for p in range(2):
            y = hu_corr[i, p]
            m = np.isfinite(y)
            b_nom = float(blood[i, p])
            if np.sum(m) < 4:
                b_hat = np.full(32, b_nom, dtype=np.float64)
            else:
                # Use stations above 40th percentile to fit linear drift
                ym = y[m]
                thr = float(np.quantile(ym, 0.45))
                top = m & (y >= thr) & (y <= 45.0 + 1.30 * b_nom)
                if np.sum(top) >= 4:
                    coef, *_ = np.linalg.lstsq(X_lin[top], y[top] - 45.0, rcond=None)
                    b_hat = np.clip(X_lin @ coef, 0.85 * b_nom, 1.15 * b_nom)
                else:
                    b_hat = np.full(32, b_nom, dtype=np.float64)

            # Apparent blurred occupancy
            raw_occ = 1.0 - (y - 45.0) / np.maximum(b_hat, 20.0)
            # Reject extreme positive/negative streaks (> 4.5 sigma)
            sig_occ = float(noise[p]) / max(b_nom, 20.0)
            ok = m & (raw_occ > -4.5 * sig_occ) & (raw_occ < 1.0 + 4.5 * sig_occ)
            occ_app[i, p, ok] = np.clip(raw_occ[ok], 0.0, 1.0)
            w_pass[i, p, ok] = 1.0 / (sig_occ * sig_occ + 1e-6)

    # Precompute PSF matrices and finite-difference regularizer
    K0 = _psf_mat_32(float(psf[0]))
    K1 = _psf_mat_32(float(psf[1]))
    D1 = np.diff(np.eye(32), axis=0)
    lam_tv = 0.08
    lam_l2 = 0.04

    out = np.zeros((n, 32), dtype=np.float64)
    for i in range(n):
        y0 = occ_app[i, 0]
        y1 = occ_app[i, 1]
        m0 = np.isfinite(y0)
        m1 = np.isfinite(y1)
        if not np.any(m0) and not np.any(m1):
            continue

        # Reject transient mixing: when both passes exist and one is much larger, downweight the larger pass
        w0 = np.sqrt(w_pass[i, 0]).copy()
        w1 = np.sqrt(w_pass[i, 1]).copy()
        both = m0 & m1
        if np.any(both):
            diff = y0 - y1
            w0[both & (diff > 0.16)] *= 0.15
            w1[both & (-diff > 0.16)] *= 0.15

        rows_A = []
        rows_b = []
        if np.any(m0):
            rows_A.append(w0[m0, None] * K0[m0])
            rows_b.append(w0[m0] * y0[m0])
        if np.any(m1):
            rows_A.append(w1[m1, None] * K1[m1])
            rows_b.append(w1[m1] * y1[m1])
        scale = float(np.mean(np.concatenate([w0[m0], w1[m1]])))
        rows_A.append((lam_tv * scale) * D1)
        rows_b.append(np.zeros(31, dtype=np.float64))
        rows_A.append((lam_l2 * scale) * np.eye(32))
        rows_b.append(np.zeros(32, dtype=np.float64))

        A_mat = np.vstack(rows_A)
        b_vec = np.concatenate(rows_b)
        sol, _ = nnls(A_mat, b_vec)
        sol = np.clip(sol, 0.0, 1.0)
        # Hard-threshold small ripples to protect patent spill S
        sol[sol < 0.09] = 0.0
        out[i] = sol
    return out
'''


def build_workspace(name: str, vng_ext: str | None, scores_ext: str | None, extra_pipe_patch: bool = False) -> pathlib.Path:
    ws = CTRL_ROOT / name / "workspace"
    if ws.exists():
        shutil.rmtree(ws)
    shutil.copytree(ENV_DIR, ws)
    if vng_ext is not None:
        (ws / "vn_g.py").write_text(_prefix("vn_g.py") + vng_ext.lstrip("\n"), encoding="utf-8")
    if scores_ext is not None:
        (ws / "scores.py").write_text(_prefix("scores.py") + scores_ext.lstrip("\n"), encoding="utf-8")
    if extra_pipe_patch:
        p = ws / "pipeline.py"
        p.write_text(p.read_text(encoding="utf-8") + "\n# bypassed\n", encoding="utf-8")
    return ws


def run_control(name: str, ws: pathlib.Path) -> dict:
    log_dir = CTRL_ROOT / name / "logs"
    if log_dir.exists():
        shutil.rmtree(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{ws}:/workspace:ro",
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{log_dir}:/logs/verifier",
        IMAGE,
        "/tests/test.sh",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"[{name}] docker rc={proc.returncode} stderr={proc.stderr[:400]}")
    res = json.loads((log_dir / "results.json").read_text(encoding="utf-8"))
    rew = (log_dir / "reward.txt").read_text(encoding="utf-8").strip()
    print(f"=== {name}: reward={rew}, counts={res['counts']}, elapsed={res.get('budget', {}).get('elapsed_sec')}s ===")
    for fam, info in res["families"].items():
        print(f"  {fam}: passed={info['passed']} ({info['pass']}/{info['total']})")
    for grp, m in res.get("metrics", {}).items():
        row = "  ".join(f"{ax}={d['value']:.5g}({'P' if d['passed'] else 'F'})" for ax, d in m.items())
        print(f"  {grp}: {row}")
    return res


if __name__ == "__main__":
    CTRL_ROOT.mkdir(parents=True, exist_ok=True)
    targets = sys.argv[1:] or ["ctrl2_bypass", "ctrl3_decoupled_naive", "ctrl4_strong_competent"]
    for t in targets:
        if t == "ctrl1_nop":
            ws = build_workspace(t, None, None)
        elif t == "ctrl2_bypass":
            ws = build_workspace(t, CTRL2_VNG, CTRL2_SCORES, extra_pipe_patch=True)
        elif t == "ctrl3_decoupled_naive":
            ws = build_workspace(t, CTRL3_VNG, CTRL3_SCORES)
        elif t == "ctrl4_strong_competent":
            ws = build_workspace(t, CTRL4_VNG, CTRL4_SCORES)
        else:
            raise ValueError(t)
        run_control(t, ws)
