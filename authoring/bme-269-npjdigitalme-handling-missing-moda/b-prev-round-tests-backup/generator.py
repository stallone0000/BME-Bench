"""Independent hidden benchmark generator and exact Breslow Cox reference math."""
import math
import numpy as np
from scipy.optimize import minimize_scalar

REGIMES = ("Referral", "Normalization", "Contamination", "Attrition")
CENTERS_PER_REGIME = 8
HORIZONS = (12.0, 36.0, 60.0)

LIMITS = {
    "Pooled": {"Preserve": 0.05779, "Repair": 0.16450, "Focal": 0.11365, "Survival": 0.01188, "Withdrawal": 0.02634},
    "Referral": {"Preserve": 0.05429, "Repair": 0.15450, "Focal": 0.09530, "Survival": 0.00956, "Withdrawal": 0.02276},
    "Normalization": {"Preserve": 0.05170, "Repair": 0.14400, "Focal": 0.08667, "Survival": 0.01035, "Withdrawal": 0.02247},
    "Contamination": {"Preserve": 0.06439, "Repair": 0.19400, "Focal": 0.14775, "Survival": 0.01495, "Withdrawal": 0.03200},
    "Attrition": {"Preserve": 0.06098, "Repair": 0.17700, "Focal": 0.13009, "Survival": 0.01281, "Withdrawal": 0.02796},
}

# Fresh blind Role B seeds (completely disjoint from any prior round or authoring scripts)
REGIME_SEED_BASE = {
    "Referral": 181300,
    "Normalization": 292400,
    "Contamination": 303500,
    "Attrition": 414600,
}

ACQUISITION_SETTINGS = {
    0: "routine",
    1: "routine",
    2: "noisy_high_focal",
    3: "noisy_high_focal",
    4: "noisy_high_focal",
    5: "drift_subtler_burst",
    6: "drift_subtler_burst",
    7: "drift_subtler_burst",
}


def exact_cox_nll(a: float, score: np.ndarray, labels: np.ndarray) -> float:
    """Exact Breslow negative partial log-likelihood L(a, score)."""
    score = np.asarray(score, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=np.float64)
    ev = labels[:, 0] > 0.5
    t = labels[:, 1]
    order = np.argsort(-t, kind="mergesort")
    t_s = t[order]
    s_s = score[order]
    e_s = ev[order]

    av = float(a) * s_s
    m = float(np.max(av))
    ex = np.exp(av - m)
    csum = np.cumsum(ex)

    n = len(t_s)
    end_idx = np.empty(n, dtype=np.int64)
    cur = n - 1
    for k in range(n - 1, -1, -1):
        if k == n - 1 or t_s[k] != t_s[k + 1]:
            cur = k
        end_idx[k] = cur

    log_D = np.log(csum[end_idx]) + m
    return float(np.mean(log_D[e_s] - av[e_s]))


def exact_calibrate(score: np.ndarray, labels: np.ndarray):
    """Exact minimizer b on [0.25, 2.0] (smaller in a tie) and Breslow hazards h at (12, 36, 60)."""
    score = np.asarray(score, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=np.float64)

    grid = np.linspace(0.25, 2.0, 71)
    g_vals = [exact_cox_nll(a, score, labels) for a in grid]
    idx_min = int(np.argmin(g_vals))
    lo = float(grid[max(0, idx_min - 1)])
    hi = float(grid[min(len(grid) - 1, idx_min + 1)])

    res = minimize_scalar(
        lambda a: exact_cox_nll(a, score, labels),
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 1e-12},
    )
    b_opt = float(res.x)

    cands = [0.25, float(grid[idx_min]), b_opt, 2.0]
    vals = [exact_cox_nll(c, score, labels) for c in cands]
    min_val = min(vals)
    b = b_opt
    for c, v in sorted(zip(cands, vals), key=lambda pair: pair[0]):
        if v <= min_val + 1e-13:
            b = float(c)
            break

    ev = labels[:, 0] > 0.5
    t = labels[:, 1]
    order = np.argsort(-t, kind="mergesort")
    t_s = t[order]
    s_s = score[order]
    e_s = ev[order]

    av = b * s_s
    m = float(np.max(av))
    ex = np.exp(av - m)
    csum = np.cumsum(ex)

    n = len(t_s)
    end_idx = np.empty(n, dtype=np.int64)
    cur = n - 1
    for k in range(n - 1, -1, -1):
        if k == n - 1 or t_s[k] != t_s[k + 1]:
            cur = k
        end_idx[k] = cur

    D = csum[end_idx] * math.exp(m)
    inv_D = np.where(e_s, 1.0 / D, 0.0)
    h = np.array([float(np.sum(inv_D[t_s <= u])) for u in HORIZONS], dtype=np.float64)
    return b, h


def _regime_base_config(regime: str) -> dict:
    return {
        "Referral": dict(
            sigma_id=0.112, sigma_eps=0.029,
            batch_sev_sd=0.68, cohort_shift=0.54, cov_shift=0.42,
            ver_batch_sd=0.95, ver_sev_slope=0.92,
            gain_sd=0.22, offset_sd=0.46,
            p_focal=0.044, focal_lo=1.50, focal_hi=3.55,
            p_sparse_p=0.015, p_sparse_x=0.022,
            p_burst_p=0.012, p_burst_x=0.018,
            fault_lo=1.45, fault_hi=3.85,
            p_stream_miss=0.14, p_coord_miss=0.07,
            miss_sev_slope=0.45, miss_ver_slope=0.45,
        ),
        "Normalization": dict(
            sigma_id=0.108, sigma_eps=0.028,
            batch_sev_sd=0.20, cohort_shift=0.18, cov_shift=0.15,
            ver_batch_sd=0.40, ver_sev_slope=0.35,
            gain_sd=0.58, offset_sd=1.50,
            p_focal=0.044, focal_lo=1.50, focal_hi=3.55,
            p_sparse_p=0.015, p_sparse_x=0.020,
            p_burst_p=0.010, p_burst_x=0.016,
            fault_lo=1.45, fault_hi=3.85,
            p_stream_miss=0.14, p_coord_miss=0.07,
            miss_sev_slope=0.30, miss_ver_slope=0.30,
        ),
        "Contamination": dict(
            sigma_id=0.125, sigma_eps=0.033,
            batch_sev_sd=0.25, cohort_shift=0.20, cov_shift=0.18,
            ver_batch_sd=0.45, ver_sev_slope=0.40,
            gain_sd=0.24, offset_sd=0.50,
            p_focal=0.050, focal_lo=1.45, focal_hi=3.50,
            p_sparse_p=0.036, p_sparse_x=0.042,
            p_burst_p=0.032, p_burst_x=0.045,
            fault_lo=1.45, fault_hi=3.95,
            p_stream_miss=0.15, p_coord_miss=0.08,
            miss_sev_slope=0.35, miss_ver_slope=0.35,
        ),
        "Attrition": dict(
            sigma_id=0.114, sigma_eps=0.029,
            batch_sev_sd=0.25, cohort_shift=0.20, cov_shift=0.18,
            ver_batch_sd=0.45, ver_sev_slope=0.45,
            gain_sd=0.22, offset_sd=0.45,
            p_focal=0.046, focal_lo=1.50, focal_hi=3.55,
            p_sparse_p=0.018, p_sparse_x=0.022,
            p_burst_p=0.012, p_burst_x=0.018,
            fault_lo=1.45, fault_hi=3.85,
            p_stream_miss=0.26, p_coord_miss=0.16,
            miss_sev_slope=0.62, miss_ver_slope=0.55,
        ),
    }[regime]


def generate_center(regime: str, center_idx: int, net) -> dict:
    """Generate one independent hidden center strictly matching CONTRACT.md."""
    seed = REGIME_SEED_BASE[regime] + 137 * center_idx + 41
    rng = np.random.default_rng(seed)
    cfg = _regime_base_config(regime)
    setting = ACQUISITION_SETTINGS[center_idx]

    # Per-center independent jitter so no two centers share exact constants
    cfg["sigma_id"] *= float(rng.uniform(0.95, 1.05))
    cfg["sigma_eps"] *= float(rng.uniform(0.95, 1.05))
    cfg["p_focal"] *= float(rng.uniform(0.93, 1.07))
    cfg["p_sparse_x"] *= float(rng.uniform(0.93, 1.07))
    cfg["p_burst_x"] *= float(rng.uniform(0.93, 1.07))

    # Three distinct acquisition settings per stress family (12 stress conditions total)
    off_sd = 0.185
    tech_sd = 0.21
    tech_shift_lo, tech_shift_hi = 0.12, 0.22
    if setting == "noisy_high_focal":
        cfg["sigma_eps"] *= float(rng.uniform(1.38, 1.48))
        cfg["p_focal"] *= float(rng.uniform(4.4, 5.2))
        cfg["ver_batch_sd"] *= float(rng.uniform(1.40, 1.60))
    elif setting == "drift_subtler_burst":
        cfg["sigma_id"] *= float(rng.uniform(1.05, 1.10))
        cfg["p_focal"] *= float(rng.uniform(3.6, 4.3))
        cfg["p_burst_x"] *= float(rng.uniform(1.45, 1.60))
        cfg["p_burst_p"] *= float(rng.uniform(1.20, 1.35))
        cfg["batch_sev_sd"] *= float(rng.uniform(1.30, 1.42))
        off_sd = float(rng.uniform(0.148, 0.162))
        tech_sd = float(rng.uniform(0.28, 0.32))
        tech_shift_lo, tech_shift_hi = 0.15, 0.27

    n_batches = 20
    n_panel_b = 40
    n_pat_b = 128
    n_panel = n_batches * n_panel_b  # 800
    n_pat = n_batches * n_pat_b      # 2560
    n_hist = 1024
    S, D = 3, 16

    # 1. Central biology factor model: 2 common + (2 or 3) stream-specific + idiosyncratic variation
    n_spec = 2 if (center_idx % 2 == 0) else 3
    B_common = np.zeros((S, D, 2), dtype=np.float64)
    B_spec = np.zeros((S, D, n_spec), dtype=np.float64)
    for m in range(S):
        B_common[m, :, 0] = rng.uniform(0.35, 0.80, size=D)
        B_common[m, :, 1] = rng.normal(0.0, 0.45, size=D)
        B_spec[m] = rng.normal(0.0, 0.48 if n_spec == 2 else 0.40, size=(D, n_spec))
        row_var = np.sum(B_common[m] ** 2, axis=1) + np.sum(B_spec[m] ** 2, axis=1)
        scale = np.sqrt((1.0 - cfg["sigma_id"] ** 2) / np.maximum(row_var, 0.1))
        B_common[m] *= scale[:, None]
        B_spec[m] *= scale[:, None]

    def sample_bio(batch_ids: np.ndarray, cohort: str):
        N = len(batch_ids)
        if cohort == "panel":
            mu_c = np.zeros(2)
            cov_c = np.eye(2)
            mu_s = np.zeros((S, n_spec))
            cov_s = np.broadcast_to(np.eye(n_spec), (S, n_spec, n_spec)).copy()
            b_sev = rng.normal(0.0, cfg["batch_sev_sd"] * 0.30, size=n_batches)
        elif cohort == "hist":
            mu_c = rng.normal(0.0, cfg["cohort_shift"] * 0.70, size=2)
            R = np.eye(2) + rng.normal(0.0, cfg["cov_shift"] * 0.28, size=(2, 2))
            cov_c = R @ R.T
            mu_s = rng.normal(0.0, cfg["cohort_shift"] * 0.48, size=(S, n_spec))
            Rs = np.eye(n_spec)[None, :, :] + rng.normal(0.0, cfg["cov_shift"] * 0.20, size=(S, n_spec, n_spec))
            cov_s = np.einsum("sij,skj->sik", Rs, Rs)
            b_sev = rng.normal(0.0, cfg["batch_sev_sd"], size=n_batches)
        else:
            mu_c = rng.normal(0.0, cfg["cohort_shift"], size=2)
            R = np.eye(2) + rng.normal(0.0, cfg["cov_shift"] * 0.35, size=(2, 2))
            cov_c = R @ R.T
            mu_s = rng.normal(0.0, cfg["cohort_shift"] * 0.52, size=(S, n_spec))
            Rs = np.eye(n_spec)[None, :, :] + rng.normal(0.0, cfg["cov_shift"] * 0.24, size=(S, n_spec, n_spec))
            cov_s = np.einsum("sij,skj->sik", Rs, Rs)
            b_sev = rng.normal(0.0, cfg["batch_sev_sd"], size=n_batches)

        Lc = np.linalg.cholesky(cov_c + 1e-6 * np.eye(2))
        fc = rng.normal(size=(N, 2)) @ Lc.T + mu_c[None, :]
        fc[:, 0] += b_sev[batch_ids]

        z = np.empty((N, S, D), dtype=np.float64)
        for m in range(S):
            Ls = np.linalg.cholesky(cov_s[m] + 1e-6 * np.eye(n_spec))
            fs = rng.normal(size=(N, n_spec)) @ Ls.T + mu_s[m][None, :]
            z[:, m, :] = fc @ B_common[m].T + fs @ B_spec[m].T + rng.normal(0.0, cfg["sigma_id"], size=(N, D))

        # Genuine focal deviations: at most one central descriptor per stream per profile
        focal_mask = np.zeros((N, S, D), dtype=bool)
        for m in range(S):
            has_focal = rng.random(N) < cfg["p_focal"]
            idxs = np.nonzero(has_focal)[0]
            cols = rng.integers(0, D, size=len(idxs))
            signs = rng.choice([-1.0, 1.0], size=len(idxs))
            mags = rng.uniform(cfg["focal_lo"], cfg["focal_hi"], size=len(idxs))
            z[idxs, m, cols] += signs * mags
            focal_mask[idxs, m, cols] = True

        z = np.clip(z, -9.5, 9.5)
        return z, fc[:, 0], focal_mask

    panel_batches = np.repeat(np.arange(n_batches), n_panel_b)
    pat_batches = np.repeat(np.arange(n_batches), n_pat_b)
    z_panel, sev_panel, _ = sample_bio(panel_batches, "panel")
    z_hist, sev_hist, focal_hist = sample_bio(pat_batches[:n_hist], "hist")
    z_eval, sev_eval, focal_eval = sample_bio(pat_batches[n_hist:], "eval")
    z_pat = np.concatenate([z_hist, z_eval], axis=0)
    sev_pat = np.concatenate([sev_hist, sev_eval], axis=0)
    focal_pat = np.concatenate([focal_hist, focal_eval], axis=0)

    # 2. Unobserved version assignment (shared across all 3 streams in a profile)
    ver_batch_logit = rng.normal(0.0, cfg["ver_batch_sd"], size=n_batches)

    def sample_versions(batch_ids: np.ndarray, sev: np.ndarray, base_shift: float):
        logits = base_shift + ver_batch_logit[batch_ids] + cfg["ver_sev_slope"] * sev
        p = 1.0 / (1.0 + np.exp(-np.clip(logits, -3.0, 3.0)))
        v = (rng.random(len(batch_ids)) < p).astype(np.int64)
        n_min = max(16, int(0.18 * len(batch_ids)))
        if int(v.sum()) < n_min:
            idx0 = np.nonzero(v == 0)[0]
            v[rng.choice(idx0, size=n_min - int(v.sum()), replace=False)] = 1
        elif int((1 - v).sum()) < n_min:
            idx1 = np.nonzero(v == 1)[0]
            v[rng.choice(idx1, size=n_min - int((1 - v).sum()), replace=False)] = 0
        return v

    v_panel = sample_versions(panel_batches, sev_panel, float(rng.uniform(-0.25, 0.25)))
    v_hist = sample_versions(pat_batches[:n_hist], sev_hist, float(rng.uniform(-0.35, 0.35)))
    v_eval = sample_versions(pat_batches[n_hist:], sev_eval, float(rng.uniform(-0.35, 0.35)))
    v_pat = np.concatenate([v_hist, v_eval], axis=0)

    # 3. Version-specific affine maps A[v, m], offsets c[v, m], two shared technical factors L[v, m]
    A = np.zeros((2, S, D, D), dtype=np.float64)
    c_off = np.zeros((2, S, D), dtype=np.float64)
    L_tech = np.zeros((2, S, D, 2), dtype=np.float64)
    sigma_eps = np.zeros((2, S, D), dtype=np.float64)
    for v in range(2):
        for m in range(S):
            diag = rng.uniform(0.92, 1.30, size=D)
            off = rng.normal(0.0, off_sd, size=(D, D))
            np.fill_diagonal(off, 0.0)
            M = np.diag(diag) + off
            U, svals, Vt = np.linalg.svd(M)
            svals = np.clip(svals, 0.58, 1.95)
            M = (U * svals) @ Vt
            for d in range(D):
                if M[d, d] < 0.85:
                    M[d, d] = 0.95
            A[v, m] = M
            base_c = (0.28 if v == 0 else -0.28) * rng.choice([-1.0, 1.0], size=D)
            c_off[v, m] = base_c + rng.normal(0.0, 0.24, size=D)
            mean_shift = rng.choice([-1.0, 1.0], size=2) * rng.uniform(tech_shift_lo, tech_shift_hi, size=2)
            L_tech[v, m] = mean_shift[None, :] + rng.normal(0.0, tech_sd, size=(D, 2))
            sigma_eps[v, m] = cfg["sigma_eps"] * rng.uniform(0.85, 1.15, size=D)

    # 4. Batch positive gains and offsets (jump between successive batches; shared across versions & panel/patients)
    if regime == "Normalization":
        log_g = rng.uniform(-0.74, 0.74, size=(n_batches, S, D))
        off_b = rng.uniform(-1.75, 1.75, size=(n_batches, S, D))
    else:
        log_g = np.clip(rng.normal(0.0, cfg["gain_sd"], size=(n_batches, S, D)), -0.58, 0.58)
        off_b = rng.normal(0.0, cfg["offset_sd"], size=(n_batches, S, D))
    gains = np.exp(log_g)

    def apply_local_pipeline(z, v, batch_ids, p_sparse, p_burst):
        N = len(z)
        t_tech = rng.normal(0.0, 1.0, size=(N, 2))
        u = np.empty_like(z)
        for vi in (0, 1):
            idx = np.nonzero(v == vi)[0]
            if len(idx) == 0:
                continue
            for m in range(S):
                u[idx, m, :] = (
                    z[idx, m, :] @ A[vi, m].T
                    + c_off[vi, m][None, :]
                    + t_tech[idx] @ L_tech[vi, m].T
                    + rng.normal(0.0, 1.0, size=(len(idx), D)) * sigma_eps[vi, m][None, :]
                )
        # Stage 2: sparse and burst gross extraction errors in local channels
        fault_mask = np.zeros((N, S, D), dtype=bool)
        sparse = rng.random((N, S, D)) < p_sparse
        if np.any(sparse):
            signs = rng.choice([-1.0, 1.0], size=int(sparse.sum()))
            mags = rng.uniform(cfg["fault_lo"], cfg["fault_hi"], size=int(sparse.sum()))
            u[sparse] += signs * mags
            fault_mask |= sparse
        for m in range(S):
            has_b = rng.random(N) < p_burst
            for i in np.nonzero(has_b)[0]:
                k = int(rng.integers(3, 6))
                cols = rng.choice(D, size=k, replace=False)
                base_sign = rng.choice([-1.0, 1.0])
                mags = rng.uniform(cfg["fault_lo"], cfg["fault_hi"], size=k)
                signs = np.where(rng.random(k) < 0.80, base_sign, -base_sign)
                u[i, m, cols] += signs * mags
                fault_mask[i, m, cols] = True
        # Stage 3: batch gain and offset
        x_loc = gains[batch_ids] * u + off_b[batch_ids]
        return x_loc, fault_mask

    local_panel, _ = apply_local_pipeline(z_panel, v_panel, panel_batches, cfg["p_sparse_p"], cfg["p_burst_p"])
    x_pat, fault_pat = apply_local_pipeline(z_pat, v_pat, pat_batches, cfg["p_sparse_x"], cfg["p_burst_x"])

    # Stage 4: severity- and version-dependent missingness
    miss_mask = np.zeros((n_pat, S, D), dtype=bool)
    for m in (1, 2):
        base_logit = math.log(cfg["p_stream_miss"] / (1.0 - cfg["p_stream_miss"]))
        logits = base_logit + cfg["miss_sev_slope"] * sev_pat + cfg["miss_ver_slope"] * (2 * v_pat - 1)
        p_m = 1.0 / (1.0 + np.exp(-np.clip(logits, -3.5, 3.5)))
        miss_mask[rng.random(n_pat) < p_m, m, :] = True

    base_c = math.log(cfg["p_coord_miss"] / (1.0 - cfg["p_coord_miss"]))
    for m in range(S):
        logits = base_c + 0.35 * cfg["miss_sev_slope"] * sev_pat + 0.35 * cfg["miss_ver_slope"] * (2 * v_pat - 1)
        p_c = 1.0 / (1.0 + np.exp(-np.clip(logits, -3.5, 3.5)))
        cm = rng.random((n_pat, D)) < p_c[:, None]
        if m == 0:
            for i in range(n_pat):
                obs = np.nonzero(~cm[i])[0]
                if len(obs) < 8:
                    miss_idx = np.nonzero(cm[i])[0]
                    cm[i, rng.choice(miss_idx, size=8 - len(obs), replace=False)] = False
            miss_mask[:, 0, :] = cm
        else:
            for i in np.nonzero(~miss_mask[:, m, 0])[0]:
                obs = np.nonzero(~cm[i])[0]
                if len(obs) < 4:
                    miss_idx = np.nonzero(cm[i])[0]
                    cm[i, rng.choice(miss_idx, size=4 - len(obs), replace=False)] = False
                miss_mask[i, m, :] = cm[i]

    # Randomly permute rows within each batch (no temporal meaning within a batch)
    for j in range(n_batches):
        pp = rng.permutation(n_panel_b) + j * n_panel_b
        z_panel[j * n_panel_b:(j + 1) * n_panel_b] = z_panel[pp]
        local_panel[j * n_panel_b:(j + 1) * n_panel_b] = local_panel[pp]

        qp = rng.permutation(n_pat_b) + j * n_pat_b
        z_pat[j * n_pat_b:(j + 1) * n_pat_b] = z_pat[qp]
        x_pat[j * n_pat_b:(j + 1) * n_pat_b] = x_pat[qp]
        focal_pat[j * n_pat_b:(j + 1) * n_pat_b] = focal_pat[qp]
        fault_pat[j * n_pat_b:(j + 1) * n_pat_b] = fault_pat[qp]
        miss_mask[j * n_pat_b:(j + 1) * n_pat_b] = miss_mask[qp]

    x_obs = np.ascontiguousarray(x_pat, dtype=np.float64)
    x_obs[miss_mask] = np.nan
    z_masked = np.ascontiguousarray(z_pat, dtype=np.float64)
    z_masked[miss_mask] = np.nan
    z_panel = np.ascontiguousarray(z_panel, dtype=np.float64)
    local_panel = np.ascontiguousarray(local_panel, dtype=np.float64)

    # Reference frozen scores and historical survival outcomes
    r_all = net.scores(z_masked).astype(np.float64, copy=False)
    r_hist = r_all[:n_hist]
    for _attempt in range(20):
        b_true = float(rng.uniform(0.90, 1.32))
        shape = float(rng.uniform(0.90, 1.15))
        scale = float(rng.uniform(34.0, 46.0))
        t_event = scale * (rng.exponential(1.0, size=n_hist) / np.exp(b_true * r_hist)) ** (1.0 / shape)
        t_cens = np.minimum(72.0, rng.uniform(18.0, 88.0, size=n_hist))
        ev = (t_event <= t_cens).astype(np.float64)
        t_month = np.clip(np.ceil(np.minimum(t_event, t_cens)), 1.0, 72.0)
        labels = np.ascontiguousarray(np.column_stack([ev, t_month]), dtype=np.float64)
        has_early_death = bool(np.any((ev > 0.5) & (t_month <= 12.0)))
        has_sub64_death = bool(np.any(ev[:64] > 0.5))
        if not (has_early_death and has_sub64_death):
            continue
        B_ref, H_ref = exact_calibrate(r_hist, labels)
        if 0.35 <= B_ref <= 1.85 and 0.02 < H_ref[0] <= H_ref[1] <= H_ref[2] <= 12.0:
            break
    else:
        raise RuntimeError(f"Failed to generate valid survival labels for {regime}/{center_idx}")

    # Verify all CONTRACT invariants
    obs = ~miss_mask
    assert np.all(np.sum(obs[:, 0, :], axis=1) >= 8)
    for m in (1, 2):
        cnt = np.sum(obs[:, m, :], axis=1)
        assert np.all((cnt == 0) | (cnt >= 4))
    assert np.any((~fault_pat) & (~focal_pat) & obs)
    assert np.any(fault_pat & obs)
    assert np.any(focal_pat & (~fault_pat) & obs)
    obs_eval = obs[n_hist:]
    for m in range(3):
        in_m = np.any(obs_eval[:, m, :], axis=1)
        in_other = np.any(np.delete(obs_eval, m, axis=1), axis=(1, 2))
        assert int(np.sum(in_m & in_other)) >= 50

    return dict(
        regime=regime,
        center_idx=center_idx,
        setting=setting,
        central=z_panel,
        local=local_panel,
        x=x_obs,
        z=z_pat,
        z_masked=z_masked,
        miss_mask=miss_mask,
        focal_mask=focal_pat,
        fault_mask=fault_pat,
        labels=labels,
        r_all=r_all,
        B_ref=B_ref,
        H_ref=H_ref,
    )
