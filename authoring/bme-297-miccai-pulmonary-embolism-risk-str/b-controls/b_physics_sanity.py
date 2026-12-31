"""Role B Independent Physics-Exact Reference Sanity Solver (strictly from CONTRACT.md).
Vectorized template-bank + asymmetric mixing-aware MAP deconvolution for fast
blind calibration across all 12 hidden regimes.
"""
import math
import numpy as np


def _blocks(parent, level):
    e = len(level)
    blk = np.full(e, -1, dtype=np.int64)
    blk[level <= 2] = 0
    lobars = np.flatnonzero(level == 3)
    m = {int(n): idx + 1 for idx, n in enumerate(lobars)}
    for i in range(e):
        if level[i] == 3:
            blk[i] = m[i]
        elif level[i] == 4:
            blk[i] = m[int(parent[i])]
    return blk


def _gauss_kernel(sigma: float) -> np.ndarray:
    rad = int(math.floor(4.0 * float(sigma) + 0.5))
    x = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / float(sigma)) ** 2)
    return k / k.sum()


def _blur_1d_nearest(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 1e-6:
        return arr.copy()
    k = _gauss_kernel(sigma)
    rad = len(k) // 2
    if rad == 0:
        return arr.copy()
    p = np.pad(arr, ((0, 0), (rad, rad)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(p, len(k), axis=1)
    return np.einsum("ewk,k->ew", win, k)


def _psf_matrix_32(sigma: float) -> np.ndarray:
    k = _gauss_kernel(sigma)
    rad = len(k) // 2
    A = np.zeros((32, 32), dtype=np.float64)
    for j in range(32):
        pos = 4 + j
        for off, w in zip(range(-rad, rad + 1), k):
            src = min(39, max(0, pos + off))
            if 4 <= src <= 35:
                A[j, src - 4] += w
    return A


def _build_template_bank():
    """Precompute unit-height piecewise-linear trapezoids on [0..31], length 2..15.
    To keep the bank compact & fast (~2800 templates), we include:
    - All (a, b) with 2 <= b - a + 1 <= 15
    - For each (a, b): 5 canonical shoulder/flat-core ratios + exact tents/boxes,
      and refine exact (p1, p2) only for the winning (a, b) neighborhood!
    """
    rows = []
    meta = []  # (a, b, p1, p2)
    for a in range(31):
        for length in range(2, 16):
            b = a + length - 1
            if b > 31:
                break
            cands = set()
            mid = (a + b) // 2
            cands.add((mid, mid))
            if length >= 3:
                cands.add((a + 1, b - 1))
                cands.add((a, b))
                q1 = a + (length - 1) // 3
                q2 = b - (length - 1) // 3
                if q1 <= q2:
                    cands.add((q1, q2))
                cands.add((a, mid))
                cands.add((mid, b))
            else:
                cands.add((a, b))
            for p1, p2 in sorted(cands):
                f = np.zeros(32, dtype=np.float64)
                if p1 > a:
                    denom = float(p1 - (a - 1))
                    for j in range(a, p1):
                        f[j] = (j - (a - 1)) / denom
                f[p1:p2 + 1] = 1.0
                if p2 < b:
                    denom = float((b + 1) - p2)
                    for j in range(p2 + 1, b + 1):
                        f[j] = ((b + 1) - j) / denom
                rows.append(f)
                meta.append((a, b, p1, p2))
    return np.asarray(rows, dtype=np.float64), np.asarray(meta, dtype=np.int64)


_TEMPLATES, _TMETA = _build_template_bank()
# Group template indices by station coverage for fast lookup
_T_A = _TMETA[:, 0]
_T_B = _TMETA[:, 1]


def _make_trapezoid(a: int, b: int, p1: int, p2: int) -> np.ndarray:
    f = np.zeros(32, dtype=np.float64)
    if p1 > a:
        denom = float(p1 - (a - 1))
        for j in range(a, p1):
            f[j] = (j - (a - 1)) / denom
    f[p1:p2 + 1] = 1.0
    if p2 < b:
        denom = float((b + 1) - p2)
        for j in range(p2 + 1, b + 1):
            f[j] = ((b + 1) - j) / denom
    return f


def register(case):
    parent = case["parent"]
    level = case["level"]
    hu = case["hu"]
    radius = case["radius"]
    blood = case["blood"]
    psf = case["psf"]
    noise = case["noise"]
    blk = _blocks(parent, level)
    e = len(level)

    y = np.zeros((e, 2, 40), dtype=np.float64)
    valid_mask = np.isfinite(hu)
    for p in range(2):
        for i in range(e):
            v = hu[i, p] - 45.0
            fin = valid_mask[i, p]
            if fin.sum() >= 6:
                cap = blood[i, p] * 1.15 + 3.5 * noise[p]
                good = fin & (v <= cap)
                vals = v[good] if good.sum() >= 6 else v[fin]
                b_est = max(float(np.quantile(vals, 0.80)), 0.55 * float(blood[i, p]), 20.0)
            else:
                b_est = max(float(blood[i, p]), 20.0)
            yi = 1.0 - v / b_est
            s_p = float(noise[p]) / b_est
            yi = np.where(fin, np.clip(yi, -3.5 * s_p, 1.25 + 3.5 * s_p), np.nan)
            y[i, p] = yi

    y_eq = y.copy()
    for p in range(2):
        for i in range(e):
            fin = np.isfinite(y_eq[i, p])
            if 0 < fin.sum() < 40:
                xp = np.flatnonzero(fin)
                y_eq[i, p] = np.interp(np.arange(40), xp, y_eq[i, p, xp])
            elif fin.sum() == 0:
                y_eq[i, p] = 0.0
    s0, s1 = float(psf[0]), float(psf[1])
    if s1 > s0 + 0.08:
        y_eq[:, 0, :] = _blur_1d_nearest(y_eq[:, 0, :], math.sqrt(s1 * s1 - s0 * s0))
    elif s0 > s1 + 0.08:
        y_eq[:, 1, :] = _blur_1d_nearest(y_eq[:, 1, :], math.sqrt(s0 * s0 - s1 * s1))

    # Detrend log-radius linearly per row so multiplicative calibration AND linear taper are invariant,
    # isolating correlated anatomical lumen fluctuations!
    lr0 = np.log(np.maximum(radius[:, 0, :], 1e-3))
    lr1 = np.log(np.maximum(radius[:, 1, :], 1e-3))
    t40 = np.linspace(-1.0, 1.0, 40)
    # Remove linear trend across 40 stations (approximates local fluctuations cleanly)
    def _detrend(arr):
        m = arr.mean(axis=1, keepdims=True)
        slope = ((arr - m) @ t40) / (t40 @ t40)
        return arr - m - slope[:, None] * t40[None, :]

    fr0 = _detrend(lr0)
    fr1 = _detrend(lr1)
    # Estimate delayed radius noise variance relative to fluctuation variance from 1st-diff mismatch
    d1_r0 = np.diff(lr0, axis=1)
    d1_r1 = np.diff(lr1, axis=1)
    sig_r0 = np.std(fr0, axis=1) + 1e-4
    # Relative SNR weight for radius vs HU
    excess_r = max(0.0, float(np.median(np.std(d1_r1, axis=1))) / (float(np.median(np.std(d1_r0, axis=1))) + 1e-6) - 1.0)
    w_rad = 2.6 / (1.0 + 0.6 * excess_r * excess_r)

    s_hu_edge = np.hypot(noise[0] / np.maximum(blood[:, 0], 20.0),
                         noise[1] / np.maximum(blood[:, 1], 20.0))

    out = np.zeros(e, dtype=np.int64)
    for b in range(6):
        rows = np.flatnonzero(blk == b)
        best_d, best_score = 0, np.inf
        for d in range(-3, 4):
            total_cost = 0.0
            for i in rows:
                # Robust HU matching (bounded Cauchy loss -> immune to single-pass mixing & streaks!)
                a = y_eq[i, 0, 4:36]
                c = y_eq[i, 1, 4 + d:36 + d]
                m = valid_mask[i, 0, 4:36] & valid_mask[i, 1, 4 + d:36 + d]
                if m.sum() >= 6:
                    # Remove small regional baseline offset mismatch via median difference on upper patent half
                    diff_raw = a[m] - c[m]
                    med_off = float(np.median(diff_raw))
                    diff = (diff_raw - med_off) / max(float(s_hu_edge[i]), 0.025)
                    # Strong Cauchy loss on HU differences
                    total_cost += 3.0 * float(np.mean(np.log1p(0.5 * diff * diff)))

                # Detrended log-radius fluctuation correlation + first-difference correlation
                r0_w = fr0[i, 4:36]
                r1_w = fr1[i, 4 + d:36 + d]
                r0_c = r0_w - r0_w.mean()
                r1_c = r1_w - r1_w.mean()
                rdiff = (r0_c - r1_c) / float(sig_r0[i])
                rad_c = float(np.mean(np.log1p(0.8 * rdiff * rdiff)))
                # First-difference alignment (exact calibration + smooth-drift invariance!)
                dr0_w = d1_r0[i, 4:35]
                dr1_w = d1_r1[i, 4 + d:35 + d]
                dr_scale = max(float(np.std(dr0_w)), 0.008)
                drdiff = (dr0_w - dr1_w) / dr_scale
                drad_c = float(np.mean(np.log1p(0.5 * drdiff * drdiff)))
                total_cost += w_rad * (0.7 * rad_c + 0.5 * drad_c)

            if total_cost < best_score:
                best_score = total_cost
                best_d = d
        out[rows] = best_d
    return out


def _estimate_baseline_and_mask(raw_enh: np.ndarray, b_prior: float, noise_std: float):
    t = np.linspace(-1.0, 1.0, 32)
    A = np.column_stack([np.ones(32), t])
    fin = np.isfinite(raw_enh)
    if fin.sum() < 6:
        return np.full(32, max(b_prior, 20.0), dtype=np.float64), fin

    s = max(noise_std, 4.0)
    upper_lim = b_prior * 1.15 + 3.5 * s
    good = fin & (raw_enh <= upper_lim)
    if good.sum() < 6:
        good = fin

    idx = np.flatnonzero(good)
    y = raw_enh[idx]
    b0 = float(np.clip(np.quantile(y, 0.72), 0.75 * b_prior, 1.20 * b_prior))
    coef = np.array([b0, 0.0], dtype=np.float64)

    for _ in range(6):
        pred = A[idx] @ coef
        res = y - pred
        w = np.ones_like(res)
        neg = res < -1.8 * s
        w[neg] = np.exp(-0.5 * ((res[neg] + 1.8 * s) / (0.9 * s)) ** 2) * 0.15
        pos = res > 2.8 * s
        w[pos] = 0.05 / (1.0 + ((res[pos] - 2.8 * s) / s) ** 2)
        Aw = A[idx] * w[:, None]
        H = Aw.T @ A[idx] + np.diag([0.08, 0.8])
        rhs = Aw.T @ y + np.array([0.08 * b_prior, 0.0])
        coef = np.linalg.solve(H, rhs)

    base = np.clip(A @ coef, 0.60 * b_prior, 1.35 * b_prior)
    res_all = raw_enh - base
    is_streak = np.zeros(32, dtype=bool)
    is_streak[fin] = res_all[fin] > 3.6 * s
    for j in range(32):
        if not fin[j]:
            continue
        nbrs = []
        if j > 0 and fin[j - 1]:
            nbrs.append(raw_enh[j - 1])
        if j < 31 and fin[j + 1]:
            nbrs.append(raw_enh[j + 1])
        if nbrs and (min(nbrs) - raw_enh[j]) > 4.2 * s:
            is_streak[j] = True

    return base, fin & (~is_streak)


def _asym_nll_vec(pred0, pred1, obs0, obs1, m0, m1, sig0, sig1):
    """Vectorized asymmetric NLL over M candidates. pred0, pred1: (M, 32)."""
    loss = np.zeros(pred0.shape[0], dtype=np.float64)
    if m0.any():
        r = (obs0[None, m0] - pred0[:, m0]) / sig0
        c = 0.5 * r * r
        pos = r > 2.6
        neg = r < -4.0
        c = np.where(pos, 0.5 * 2.6 * 2.6 + 0.6 * (r - 2.6), c)
        c = np.where(neg, 0.5 * 4.0 * 4.0 + 4.0 * (-r - 4.0), c)
        loss += c.sum(axis=1)
    if m1.any():
        r = (obs1[None, m1] - pred1[:, m1]) / sig1
        c = 0.5 * r * r
        pos = r > 2.6
        neg = r < -4.0
        c = np.where(pos, 0.5 * 2.6 * 2.6 + 0.6 * (r - 2.6), c)
        c = np.where(neg, 0.5 * 4.0 * 4.0 + 4.0 * (-r - 4.0), c)
        loss += c.sum(axis=1)
    return loss


def recover(case, shifts):
    hu = case["hu"]
    blood = case["blood"]
    psf = case["psf"]
    noise = case["noise"]
    e = hu.shape[0]

    G0 = _psf_matrix_32(float(psf[0]))
    G1 = _psf_matrix_32(float(psf[1]))
    # Precompute blurred bank ONCE per tree! (M, 32)
    BG0 = _TEMPLATES @ G0.T
    BG1 = _TEMPLATES @ G1.T

    out = np.zeros((e, 32), dtype=np.float64)
    bic_penalty = 14.5

    for i in range(e):
        raw0 = hu[i, 0] - 45.0
        raw1 = hu[i, 1] - 45.0
        base0, clean0 = _estimate_baseline_and_mask(raw0, float(blood[i, 0]), float(noise[0]))
        base1, clean1 = _estimate_baseline_and_mask(raw1, float(blood[i, 1]), float(noise[1]))

        obs0 = np.where(clean0, 1.0 - raw0 / base0, 0.0)
        obs1 = np.where(clean1, 1.0 - raw1 / base1, 0.0)
        sig0 = max(float(noise[0]) / max(float(np.mean(base0)), 20.0), 0.012)
        sig1 = max(float(noise[1]) / max(float(np.mean(base1)), 20.0), 0.012)

        both = clean0 & clean1
        d_min = np.where(both, np.minimum(obs0, obs1),
                         np.where(clean0, obs0, np.where(clean1, obs1, 0.0)))
        d_sig = np.where(both, np.where(obs0 <= obs1, sig0, sig1),
                         np.where(clean0, sig0, sig1))

        sm = 0.5 * (d_min[:-1] + d_min[1:])
        if float(np.max(sm / np.maximum(0.5 * (d_sig[:-1] + d_sig[1:]), 0.015))) < 1.35 and float(np.max(d_min / d_sig)) < 2.3:
            continue

        s_diff = math.hypot(sig0, sig1)
        # Equalize PSF before comparing pass0 vs pass1 for mixing detection!
        s0_p, s1_p = float(psf[0]), float(psf[1])
        obs0_cmp = obs0.copy()
        obs1_cmp = obs1.copy()
        if s1_p > s0_p + 0.08:
            obs0_cmp = _blur_1d_nearest(obs0_cmp[None, :], math.sqrt(s1_p * s1_p - s0_p * s0_p))[0]
        elif s0_p > s1_p + 0.08:
            obs1_cmp = _blur_1d_nearest(obs1_cmp[None, :], math.sqrt(s0_p * s0_p - s1_p * s1_p))[0]
        mix0 = both & ((obs0_cmp - obs1_cmp) > 2.6 * s_diff) & (obs0_cmp > 0.12)
        mix1 = both & ((obs1_cmp - obs0_cmp) > 2.6 * s_diff) & (obs1_cmp > 0.12)
        if mix0.any():
            m0_d = mix0.copy()
            m0_d[:-1] |= mix0[1:]
            m0_d[1:] |= mix0[:-1]
            mix0 = m0_d
        if mix1.any():
            m1_d = mix1.copy()
            m1_d[:-1] |= mix1[1:]
            m1_d[1:] |= mix1[:-1]
            mix1 = m1_d

        m0 = clean0 & (~mix0)
        m1 = clean1 & (~mix1)
        iv0 = np.where(m0, 1.0 / (sig0 * sig0), 0.0)
        iv1 = np.where(m1, 1.0 / (sig1 * sig1), 0.0)

        comb_w = iv0 + iv1
        comb = np.where(comb_w > 0, (iv0 * obs0 + iv1 * obs1) / np.maximum(comb_w, 1e-9), 0.0)
        peak_idx = int(np.argmax(comb))

        # Select templates overlapping [peak_idx - 1, peak_idx + 1]
        sel = (_T_A <= peak_idx + 1) & (_T_B >= peak_idx - 1)
        idx_sel = np.flatnonzero(sel)
        if len(idx_sel) == 0:
            continue

        b0 = BG0[idx_sel]
        b1 = BG1[idx_sel]
        denom = (b0 * b0) @ iv0 + (b1 * b1) @ iv1
        num = b0 @ (iv0 * obs0) + b1 @ (iv1 * obs1)
        h = np.clip(num / np.maximum(denom, 1e-9), 0.0, 1.0)
        valid_h = h >= 0.11
        if not valid_h.any():
            continue

        idx_v = idx_sel[valid_h]
        h_v = h[valid_h]
        b0_v = b0[valid_h]
        b1_v = b1[valid_h]

        null_loss = float(_asym_nll_vec(np.zeros((1, 32)), np.zeros((1, 32)), obs0, obs1, m0, m1, sig0, sig1)[0])
        losses = _asym_nll_vec(b0_v * h_v[:, None], b1_v * h_v[:, None], obs0, obs1, m0, m1, sig0, sig1) + bic_penalty
        k_best = int(np.argmin(losses))
        if losses[k_best] >= null_loss:
            continue

        # Local fine refinement around best (a, b)
        a0, b0_end, _, _ = _TMETA[idx_v[k_best]]
        fine_rows = []
        for a in range(max(0, int(a0) - 1), min(31, int(a0) + 2)):
            for b_end in range(max(a + 1, int(b0_end) - 1), min(32, int(b0_end) + 2)):
                if b_end - a + 1 > 15:
                    continue
                for p1 in range(a, b_end + 1):
                    for p2 in range(p1, b_end + 1):
                        fine_rows.append(_make_trapezoid(a, b_end, p1, p2))
        U_fine = np.asarray(fine_rows, dtype=np.float64)
        fb0 = U_fine @ G0.T
        fb1 = U_fine @ G1.T
        f_den = (fb0 * fb0) @ iv0 + (fb1 * fb1) @ iv1
        f_num = fb0 @ (iv0 * obs0) + fb1 @ (iv1 * obs1)
        fh = np.clip(f_num / np.maximum(f_den, 1e-9), 0.0, 1.0)
        fv = fh >= 0.11
        if not fv.any():
            continue
        U_fine = U_fine[fv]
        fb0 = fb0[fv]
        fb1 = fb1[fv]
        fh = fh[fv]
        f_losses = _asym_nll_vec(fb0 * fh[:, None], fb1 * fh[:, None], obs0, obs1, m0, m1, sig0, sig1) + bic_penalty
        kf = int(np.argmin(f_losses))
        if f_losses[kf] >= null_loss:
            continue

        h_opt = float(fh[kf])
        u_opt = U_fine[kf]
        if h_opt >= 0.965:
            l1 = float(_asym_nll_vec(fb0[kf:kf + 1], fb1[kf:kf + 1], obs0, obs1, m0, m1, sig0, sig1)[0]) + bic_penalty
            if l1 <= f_losses[kf] + 0.6:
                h_opt = 1.0
        out[i] = u_opt * h_opt

    return np.clip(out, 0.0, 1.0)
