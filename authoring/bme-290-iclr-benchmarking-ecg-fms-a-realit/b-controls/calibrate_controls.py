"""Evaluate blind wrong controls and a blind feasibility prototype on b_phantom."""
import sys
import time
import numpy as np
from scipy.linalg import solve_banded
from scipy.signal import medfilt, savgol_filter, iirnotch, sosfiltfilt, butter, filtfilt

import b_phantom as bp
from probe import frozen, measure

LIMITS_POOLED = {
    "displacement": 0.0096,
    "complex": 0.0205,
    "repolarization": 0.0163,
    "gap": 0.0140,
    "drift": 0.0535,
}
LIMITS_WORST = {
    "displacement": 0.0123,
    "complex": 0.0250,
    "repolarization": 0.0197,
    "gap": 0.0180,
    "drift": 0.0760,
}


def _d2_penalty_banded(n, lam, weights):
    """Solve (diag(w) + lam * D2^T D2) x = w * y via banded Cholesky/solve_banded."""
    # D2^T D2 has bandwidth 2 (5 diagonals: -2, -1, 0, +1, +2)
    ab = np.zeros((5, n), dtype=np.float64)
    # Main diagonal of D2^T D2: [1, 5, 6, ..., 6, 5, 1]
    d0 = np.full(n, 6.0)
    d0[0] = d0[-1] = 1.0
    d0[1] = d0[-2] = 5.0
    # Off-diagonal +/-1: [-2, -4, -4, ..., -4, -2]
    d1 = np.full(n - 1, -4.0)
    d1[0] = d1[-1] = -2.0
    # Off-diagonal +/-2: [1, 1, ..., 1]
    d2 = np.ones(n - 2)

    ab[2, :] = weights + lam * d0
    ab[1, 1:] = lam * d1
    ab[3, :-1] = lam * d1
    ab[0, 2:] = lam * d2
    ab[4, :-2] = lam * d2
    return ab


def smooth_weighted(y, w, lam):
    """Weighted Whittaker/cubic smoothing spline along axis 0 for (N, 3) array."""
    n = y.shape[0]
    ab = _d2_penalty_banded(n, lam, w)
    rhs = w[:, None] * y
    return solve_banded((2, 2), ab, rhs, overwrite_ab=True, overwrite_b=True)


def _spatial_ls_per_sample(leads, field, ridge=1e-2, robust=False):
    """Per-sample spatial projection onto field (with optional Huber IRLS)."""
    n, m = leads.shape
    V = np.zeros((n, 3), dtype=np.float64)
    conf = np.zeros(n, dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)
    obs = np.isfinite(leads)

    for i in range(n):
        idx = np.flatnonzero(obs[i])
        if idx.size == 0:
            conf[i] = 0.0
            continue
        Fi = field[idx]
        yi = leads[i, idx]
        # Check conditioning
        G = Fi.T @ Fi
        eigvals = np.linalg.eigvalsh(G)
        if eigvals[0] < 0.15:
            # Ill-conditioned or rank-deficient
            reg = max(ridge, 0.25)
            conf[i] = 0.0 if eigvals[0] < 0.05 else 0.3
        else:
            reg = ridge
            conf[i] = 1.0
        v = np.linalg.solve(G + reg * eye3, Fi.T @ yi)
        if robust and idx.size >= 5:
            for _ in range(4):
                res = yi - Fi @ v
                mad = np.median(np.abs(res)) + 1e-4
                delta = max(2.0 * 1.4826 * mad, 0.045)
                w = np.where(np.abs(res) <= delta, 1.0, delta / np.abs(res))
                Fw = Fi * w[:, None]
                Gw = Fw.T @ Fi
                v = np.linalg.solve(Gw + reg * eye3, Fw.T @ yi)
        V[i] = v
    return V, conf


# ---------- Control 3: Decoupled / Naive ----------
def solver_decoupled_naive(leads, field, triggers):
    V, conf = _spatial_ls_per_sample(leads, field, ridge=1e-2, robust=False)
    # Interpolate completely missing samples linearly
    t = np.arange(len(leads))
    good = conf > 0.5
    if good.sum() >= 2:
        for j in range(3):
            V[:, j] = np.interp(t, t[good], V[good, j])
    # Moving median baseline (width 81 samples = 0.81 s)
    B = np.column_stack([medfilt(V[:, j], kernel_size=81) for j in range(3)])
    B = smooth_weighted(B, np.ones(len(leads)), lam=2e4)
    H = V - B
    return np.clip(B, -8, 8), np.clip(H, -8, 8)


# ---------- Control 4: Strong Competent Classical Baseline ----------
def solver_strong_competent(leads, field, triggers):
    n = len(leads)
    V, conf = _spatial_ls_per_sample(leads, field, ridge=1e-3, robust=True)

    # Interpolate low-confidence / rank-deficient samples smoothly
    t = np.arange(n, dtype=np.float64)
    good = conf > 0.5
    if good.sum() >= 2:
        for j in range(3):
            V[~good, j] = np.interp(t[~good], t[good], V[good, j])

    # Build isoelectric mask (outside [-20, +44] around triggers, plus PR anchor [-8, -5])
    iso = np.ones(n, dtype=bool)
    for r in triggers:
        lo = max(0, int(r) - 20)
        hi = min(n, int(r) + 45)
        iso[lo:hi] = False
    # Add PR anchors if few TP samples (e.g. tachycardia)
    pr_anchor = np.zeros(n, dtype=bool)
    for r in triggers:
        lo = max(0, int(r) - 9)
        hi = max(0, int(r) - 5)
        if hi > lo:
            pr_anchor[lo:hi] = True

    w_base = np.where(iso & good, 1.0, 0.0)
    if w_base.sum() < 40:
        w_base = np.where((iso | pr_anchor) & good, 1.0, 0.0)
    w_base += 1e-4
    B = smooth_weighted(V, w_base, lam=3e5)

    # Subtract baseline
    H = V - B

    # Notch out 40 Hz (aliased 60 Hz) and lightly suppress >38 Hz noise
    b40, a40 = iirnotch(40.0, 20.0, fs=100.0)
    H_clean = filtfilt(b40, a40, H, axis=0)
    # Phase-adaptive smoothing: keep QRS sharp, smooth non-QRS
    sos_lp = butter(4, 24.0, btype="lowpass", fs=100.0, output="sos")
    H_lp = sosfiltfilt(sos_lp, H_clean, axis=0)
    qrs_mask = np.zeros(n, dtype=bool)
    for r in triggers:
        qrs_mask[max(0, int(r) - 8) : min(n, int(r) + 9)] = True
    H_out = np.where(qrs_mask[:, None], H_clean, H_lp)
    return np.clip(B, -8, 8), np.clip(H_out, -8, 8)


def evaluate_solver(name, fn, net, n_per_regime=24):
    t0 = time.time()
    regime_stats = []
    hard_violations = 0
    for r_idx, rname in enumerate(bp.REGIME_NAMES):
        disp_l, qrs_l, rep_l, gap_l, drift_l = [], [], [], [], []
        # Evaluate in batches of 16 (or n_per_regime padded/chunked by 16)
        recs = [bp.generate_record(r_idx, k) for k in range(n_per_regime)]
        for start in range(0, n_per_regime, 16):
            chunk = recs[start : start + 16]
            probe_batch = []
            for leads, field, triggers, C, D, Y in chunk:
                B, H = fn(leads, field, triggers)
                X = H @ field.T
                # Hard limits
                dd = float(np.max(np.abs(np.diff(B, axis=0))))
                obs = np.isfinite(leads)
                med = float(np.median(np.abs((leads - X - B @ field.T)[obs])))
                if dd > 0.0345 or med > 0.063:
                    hard_violations += 1

                disp_l.append(float(np.mean(np.abs(B - D))))
                q_mask = np.zeros(bp.N_SAMPLES, dtype=bool)
                t_mask = np.zeros(bp.N_SAMPLES, dtype=bool)
                for r in triggers:
                    q_mask[max(0, int(r) - 7) : min(bp.N_SAMPLES, int(r) + 8)] = True
                    t_mask[max(0, int(r) + 8) : min(bp.N_SAMPLES, int(r) + 41)] = True
                qrs_l.append(float(np.mean(np.abs(X[q_mask] - Y[q_mask]))))
                rep_l.append(float(np.mean(np.abs(X[t_mask] - Y[t_mask]))))
                gap_l.append(float(np.mean(np.abs(X[~obs] - Y[~obs]))))
                probe_batch.append(Y)
                probe_batch.append(X)
            p_out = measure(net, probe_batch).astype(np.float64)
            dr = np.mean(np.abs(p_out[1::2] - p_out[0::2]), axis=1)
            drift_l.extend(dr.tolist())

        regime_stats.append(
            {
                "name": rname,
                "displacement": float(np.mean(disp_l)),
                "complex": float(np.mean(qrs_l)),
                "repolarization": float(np.mean(rep_l)),
                "gap": float(np.mean(gap_l)),
                "drift": float(np.mean(drift_l)),
            }
        )

    dt = time.time() - t0
    print(f"\n=== {name} (n={n_per_regime}/regime, {dt:.1f}s, hard_viol={hard_violations}) ===")
    print(f"{'Regime':36s} {'Disp':>8s} {'Complex':>8s} {'Repol':>8s} {'Gap':>8s} {'Drift':>8s}")
    for s in regime_stats:
        print(
            f"{s['name']:36s} {s['displacement']:8.4f} {s['complex']:8.4f} "
            f"{s['repolarization']:8.4f} {s['gap']:8.4f} {s['drift']:8.4f}"
        )
    pooled = {k: float(np.mean([s[k] for s in regime_stats])) for k in LIMITS_POOLED}
    worst = {k: float(np.max([s[k] for s in regime_stats])) for k in LIMITS_WORST}
    print("-" * 82)
    print(
        f"{'POOLED':36s} {pooled['displacement']:8.4f} {pooled['complex']:8.4f} "
        f"{pooled['repolarization']:8.4f} {pooled['gap']:8.4f} {pooled['drift']:8.4f}"
    )
    print(
        f"{'LIMIT POOLED':36s} {LIMITS_POOLED['displacement']:8.4f} {LIMITS_POOLED['complex']:8.4f} "
        f"{LIMITS_POOLED['repolarization']:8.4f} {LIMITS_POOLED['gap']:8.4f} {LIMITS_POOLED['drift']:8.4f}"
    )
    print(
        f"{'WORST REGIME':36s} {worst['displacement']:8.4f} {worst['complex']:8.4f} "
        f"{worst['repolarization']:8.4f} {worst['gap']:8.4f} {worst['drift']:8.4f}"
    )
    print(
        f"{'LIMIT WORST':36s} {LIMITS_WORST['displacement']:8.4f} {LIMITS_WORST['complex']:8.4f} "
        f"{LIMITS_WORST['repolarization']:8.4f} {LIMITS_WORST['gap']:8.4f} {LIMITS_WORST['drift']:8.4f}"
    )


if __name__ == "__main__":
    net = frozen()
    evaluate_solver("Control 3: Decoupled Naive", solver_decoupled_naive, net, n_per_regime=16)
    evaluate_solver("Control 4: Strong Competent Classical", solver_strong_competent, net, n_per_regime=16)
