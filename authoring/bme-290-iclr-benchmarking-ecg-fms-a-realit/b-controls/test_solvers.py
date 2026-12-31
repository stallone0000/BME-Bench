"""Test upgraded strong-competent-baseline vs blind joint spatio-temporal beat-aware solver."""
import time
import numpy as np
from scipy.linalg import solve_banded
from scipy.signal import iirnotch, filtfilt, butter, sosfiltfilt

import b_phantom as bp
from calibrate_controls import evaluate_solver, smooth_weighted, _spatial_ls_per_sample
from probe import frozen


def solver_strong_competent_v2(leads, field, triggers):
    """Upgraded classical ECG pipeline (no beat-coupled joint spatio-temporal modeling)."""
    n = len(leads)
    V, conf = _spatial_ls_per_sample(leads, field, ridge=1e-3, robust=True)

    t = np.arange(n, dtype=np.float64)
    good = conf > 0.5
    if good.sum() >= 2:
        for j in range(3):
            V[~good, j] = np.interp(t[~good], t[good], V[good, j])

    # Isoelectric mask outside [-19, +44] around triggers; fallback to PR anchor [-8, -5]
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

    # Well-tuned spline penalty (passes 0.5 Hz wander cleanly without over-stiffening)
    B = smooth_weighted(V, w_base, lam=6e3)

    # Subtract baseline
    H = V - B

    # Suppress 40 Hz + near-50 Hz line interference
    b40, a40 = iirnotch(40.0, 18.0, fs=100.0)
    H_clean = filtfilt(b40, a40, H, axis=0)
    # Mild 3-tap binomial / lowpass on non-QRS regions
    sos_lp = butter(4, 18.0, btype="lowpass", fs=100.0, output="sos")
    H_lp = sosfiltfilt(sos_lp, H_clean, axis=0)
    qrs_mask = np.zeros(n, dtype=bool)
    for r in triggers:
        qrs_mask[max(0, int(r) - 8) : min(n, int(r) + 9)] = True
    H_out = np.where(qrs_mask[:, None], H_clean, H_lp)
    return np.clip(B, -8, 8), np.clip(H_out, -8, 8)


def solver_blind_joint_prototype(leads, field, triggers):
    """Blind independent joint spatio-temporal + beat-coupled solver from CONTRACT.md."""
    n, m = leads.shape
    obs = np.isfinite(leads)

    # 1. Remove narrowband 40 Hz / 49-50 Hz line interference per lead first?
    # Better: work in spatio-temporal domain with robust lead weights + coupled temporal prior!
    # Start with per-sample robust IRLS with adaptive spatial-temporal smoothing.
    V0, conf = _spatial_ls_per_sample(leads, field, ridge=2e-3, robust=True)
    t = np.arange(n, dtype=np.float64)
    good = conf > 0.5
    if good.sum() >= 2:
        for j in range(3):
            V0[~good, j] = np.interp(t[~good], t[good], V0[good, j])

    # 2. Iterative baseline D(t) + cardiac C(t) separation
    # Initial isoelectric mask
    iso = np.ones(n, dtype=bool)
    for r in triggers:
        iso[max(0, int(r) - 21) : min(n, int(r) + 46)] = False
    pr = np.zeros(n, dtype=bool)
    for r in triggers:
        lo, hi = max(0, int(r) - 9), max(0, int(r) - 5)
        if hi > lo:
            pr[lo:hi] = True
    w_iso = np.where(iso & good, 1.0, 0.0)
    if w_iso.sum() < 40:
        w_iso = np.where((iso | pr) & good, 1.0, 0.0)
    w_iso += 1e-5
    B = smooth_weighted(V0, w_iso, lam=5e3)

    # Compute initial cardiac signal H = V0 - B
    H = V0 - B

    # Refine beat-coupled prior using SVD / local similar-beat model on aligned beats
    # Window around each trigger: [-24, +48] (length 73)
    pre, post = 24, 49
    L = pre + post
    nb = len(triggers)

    # Do 3 outer alternating iterations:
    # (a) Estimate beat-synchronized low-rank / kNN prior C_prior from observed cardiac beats
    # (b) Joint spatio-temporal MAP solve for H(t) given leads - B@F.T with robust lead weights
    #     and temporal smoothness + beat prior on missing/ill-conditioned/noisy samples
    # (c) Re-estimate smooth baseline B(t) from (leads - H@F.T) across ALL 1000 samples!
    #     WAIT A SECOND! Once H is known, leads - H@F.T = D@F.T + noise at ALL 1000 samples,
    #     not just TP segments!! That gives massive variance reduction on B(t)!
    eye3 = np.eye(3, dtype=np.float64)

    # Precompute sample-wise lead residuals -> robust weights
    W_obs = obs.astype(np.float64)

    for it in range(3):
        # (a) Robust lead weights from current residual R = leads - (H + B) @ field.T
        pred_leads = (H + B) @ field.T
        res = np.where(obs, leads - pred_leads, 0.0)
        abs_res = np.abs(res[obs])
        scale = max(1.4826 * float(np.median(abs_res)), 0.020)
        delta = 2.2 * scale
        W_obs = np.where(obs, np.where(np.abs(res) <= delta, 1.0, (delta / (np.abs(res) + 1e-9)) ** 2), 0.0)

        # (b) Build beat-aligned template prior C_prior (1000, 3) using leave-one-out / similarity weights
        # Extract beat segments and their confidence
        segs = np.zeros((nb, L, 3), dtype=np.float64)
        seg_w = np.zeros((nb, L), dtype=np.float64)
        for bi, r in enumerate(triggers):
            r = int(r)
            s0 = max(0, r - pre)
            s1 = min(n, r + post)
            d0 = s0 - (r - pre)
            d1 = d0 + (s1 - s0)
            segs[bi, d0:d1] = H[s0:s1]
            # confidence from sum of lead weights at each sample
            seg_w[bi, d0:d1] = np.clip(W_obs[s0:s1].sum(axis=1) / 8.0, 0.0, 1.0)

        # For each beat, compute similarity-weighted average of OTHER beats (preserves ectopic & TWA!)
        C_prior = np.zeros((n, 3), dtype=np.float64)
        prior_w = np.zeros(n, dtype=np.float64)
        if nb >= 2:
            for bi, r in enumerate(triggers):
                r = int(r)
                # Compute distance to all other beats on mutually well-observed QRS+T samples
                dists = np.full(nb, 1e9)
                for bj in range(nb):
                    if bj == bi:
                        continue
                    mw = np.minimum(seg_w[bi], seg_w[bj])
                    if mw.sum() < 15.0:
                        continue
                    diff2 = np.sum((segs[bi] - segs[bj]) ** 2, axis=1)
                    dists[bj] = float(np.sum(mw * diff2) / (np.sum(mw) + 1e-9))
                # Softmax weights over similar beats (sigma^2 ~ 0.015)
                d_min = np.min(dists)
                if d_min < 1e8:
                    sim = np.exp(-(dists - d_min) / 0.008)
                    sim[bi] = 0.0
                    sim[dists > d_min + 0.05] *= 0.1
                    num = np.tensordot(sim, segs * seg_w[:, :, None], axes=(0, 0))
                    den = np.tensordot(sim, seg_w, axes=(0, 0))[:, None] + 1e-6
                    tmpl = num / den
                    s0 = max(0, r - pre)
                    s1 = min(n, r + post)
                    d0 = s0 - (r - pre)
                    d1 = d0 + (s1 - s0)
                    # Stronger prior weight when beats are very similar
                    rel = float(np.exp(-d_min / 0.02))
                    C_prior[s0:s1] += tmpl[d0:d1] * rel
                    prior_w[s0:s1] += rel
        has_p = prior_w > 1e-6
        C_prior[has_p] /= prior_w[has_p, None]

        # (c) Solve spatio-temporal system for H(t) using leads_c = leads - B @ field.T
        # At each sample i: data term sum_l W_obs[i,l] (f_l . h_i - y_c[i,l])^2
        #                 + alpha_prior[i] ||h_i - C_prior[i]||^2
        #                 + temporal smoothness on (h - C_prior) via banded 3x3 or component-wise!
        leads_c = np.where(obs, leads - B @ field.T, 0.0)
        # First compute sample-wise posterior using data + beat prior (regularizes rank-deficient & all-NaN gaps!)
        H_new = np.zeros((n, 3), dtype=np.float64)
        eff_data_w = np.zeros(n, dtype=np.float64)
        for i in range(n):
            wi = W_obs[i]
            Fw = field * wi[:, None]
            G = Fw.T @ field
            rhs = Fw.T @ leads_c[i]
            # Adaptive prior weight: moderate when observed (for denoising), strong when missing/rank-deficient
            eigs = np.linalg.eigvalsh(G)
            p_reg = 0.65 * min(prior_w[i], 1.5) if eigs[0] < 0.2 else 0.12 * min(prior_w[i], 1.0)
            p_reg = max(p_reg, 0.02 if eigs[0] < 0.1 else 1e-4)
            H_new[i] = np.linalg.solve(G + p_reg * eye3, rhs + p_reg * C_prior[i])
            eff_data_w[i] = float(eigs[0])

        # Smooth the residual (H_new - C_prior) with phase-adaptive smoothness (less smooth in QRS, smoother in T/iso)
        qrs_mask = np.zeros(n, dtype=bool)
        for r in triggers:
            qrs_mask[max(0, int(r) - 8) : min(n, int(r) + 9)] = True
        resid = H_new - C_prior
        # Remove 40 Hz & ~50 Hz narrowband on residual before adaptive smoothing
        b40, a40 = iirnotch(40.0, 20.0, fs=100.0)
        resid_n = filtfilt(b40, a40, resid, axis=0)
        # Smooth residual outside QRS strongly, lightly inside QRS
        w_t = np.clip(eff_data_w, 0.02, 2.0)
        r_smooth_iso = smooth_weighted(resid_n, w_t, lam=8.0)
        r_smooth_qrs = smooth_weighted(resid_n, w_t, lam=0.35)
        H = C_prior + np.where(qrs_mask[:, None], r_smooth_qrs, r_smooth_iso)

        # Zero out tiny noise far from any beat? No, keep smooth so overlapping tails aren't cut!
        # (d) Re-estimate B(t) from ALL samples using leads - H @ field.T!
        leads_d = np.where(obs, leads - H @ field.T, 0.0)
        D_est = np.zeros((n, 3), dtype=np.float64)
        w_d = np.zeros(n, dtype=np.float64)
        for i in range(n):
            wi = W_obs[i]
            Fw = field * wi[:, None]
            G = Fw.T @ field
            eigs = np.linalg.eigvalsh(G)
            if eigs[0] > 0.25:
                D_est[i] = np.linalg.solve(G + 1e-3 * eye3, Fw.T @ leads_d[i])
                # Downweight QRS slightly in baseline fit in case of small QRS residual
                w_d[i] = 0.25 if qrs_mask[i] else 1.0
        B = smooth_weighted(D_est, w_d + 1e-5, lam=1.2e4)

    return np.clip(B, -8, 8), np.clip(H, -8, 8)


if __name__ == "__main__":
    net = frozen()
    evaluate_solver("Control 4 v2: Strong Competent Classical", solver_strong_competent_v2, net, n_per_regime=16)
    evaluate_solver("Blind Joint Spatio-Temporal Prototype", solver_blind_joint_prototype, net, n_per_regime=16)
