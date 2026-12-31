"""Independent adversarial phantom generator for bilateral elective planning."""
from __future__ import annotations

import numpy as np

REGIME_NAMES = (
    "lateralized_high_artifact",
    "bilateral_narrow_washout",
    "discordant_scans_high_dropout",
    "setup_sensitive_cord_tight",
    "heavy_field_overlap_crossdose",
    "coupled_dvh_multi_stress",
)

REGIME_SEEDS = (
    410019,
    420031,
    430047,
    440063,
    450079,
    460097,
)

BOUNDARY_SEED = 400009
EVIDENCE_SEED = 400003


def ref_unilateral_prior(theta_side: np.ndarray) -> np.ndarray:
    """Exact independent float64 prior over 16 unilateral binary states."""
    p = np.asarray(theta_side, dtype=np.float64)
    out = np.empty(16, dtype=np.float64)
    for s in range(16):
        b0 = (s >> 3) & 1
        b1 = (s >> 2) & 1
        b2 = (s >> 1) & 1
        b3 = s & 1
        bits = (b0, b1, b2, b3)
        prob = 1.0
        for j in range(4):
            q0 = 1.0 - p[j]
            if j > 0 and bits[j - 1] == 1:
                q0 *= 1.0 - p[j + 3]
            prob *= (1.0 - q0) if bits[j] == 1 else q0
        out[s] = prob
    return out


def ref_unilateral_evidence(findings: np.ndarray, calibration: np.ndarray) -> np.ndarray:
    """Exact independent float64 observation likelihood over 16 unilateral states."""
    ev = np.empty(16, dtype=np.float64)
    for s in range(16):
        val = 1.0
        for lvl in range(4):
            st = (s >> (3 - lvl)) & 1
            for m in range(2):
                obs = int(findings[m, lvl])
                if obs == -1:
                    continue
                spec = float(calibration[m, lvl, 0])
                sens = float(calibration[m, lvl, 1])
                if st == 0:
                    val *= spec if obs == 0 else (1.0 - spec)
                else:
                    val *= (1.0 - sens) if obs == 0 else sens
        ev[s] = val
    return ev


_STATES_256 = np.arange(256, dtype=np.int32)
_OMIT_MAT = ((_STATES_256[None, :] & (255 ^ _STATES_256[:, None])) != 0).astype(np.float64)


def ref_assess(theta: np.ndarray, scans: np.ndarray, cal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact independent float64 posterior (D,16,16) and miss (D,256)."""
    D = theta.shape[0]
    post = np.empty((D, 16, 16), dtype=np.float64)
    miss = np.empty((D, 256), dtype=np.float64)
    for d in range(D):
        pi = ref_unilateral_prior(theta[d, 0])
        pc = ref_unilateral_prior(theta[d, 1])
        ei = ref_unilateral_evidence(scans[:, :4], cal[d, :, :4, :])
        ec = ref_unilateral_evidence(scans[:, 4:], cal[d, :, 4:, :])
        joint = np.outer(ei, ec) * np.outer(pi, pc)
        joint /= np.sum(joint)
        post[d] = joint
        # Direct sum over omitted states avoids 1 - (1 - eps) cancellation.
        miss[d] = _OMIT_MAT @ joint.reshape(256)
    return post, miss


def linear_percentile_975(vals: np.ndarray) -> float:
    """Exact linear-interpolated 97.5th percentile per CONTRACT.md."""
    s = np.sort(np.asarray(vals, dtype=np.float64))
    D = len(s)
    idx = 0.975 * (D - 1)
    lo = int(np.floor(idx))
    hi = int(np.ceil(idx))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (idx - lo) * (s[hi] - s[lo]))


def eligible_masks_info(scans: np.ndarray, miss: np.ndarray, tau: float) -> tuple[list[int], np.ndarray, int]:
    pos_mask = 0
    for lvl in range(8):
        if int(scans[0, lvl]) == 1 or int(scans[1, lvl]) == 1:
            pos_mask |= 1 << (7 - lvl)
    q975 = np.array([linear_percentile_975(miss[:, f]) for f in range(256)], dtype=np.float64)
    E = [f for f in range(256) if (f & pos_mask) == pos_mask and q975[f] < tau]
    return E, q975, pos_mask


def marginal_involvement(post: np.ndarray) -> np.ndarray:
    avg = post.mean(axis=0).reshape(256)
    p = np.empty(8, dtype=np.float64)
    for i in range(8):
        bit = 1 << (7 - i)
        p[i] = float(avg[(_STATES_256 & bit) != 0].sum())
    return p


def _make_view_matrix(rng: np.random.Generator, N: int) -> np.ndarray:
    """Well-conditioned nonnegative multi-frame tomographic projection (8, N, 36)."""
    view = np.zeros((8, N, 36), dtype=np.float64)
    for t in range(8):
        perm36 = rng.permutation(36)
        for j in range(N):
            k_hit = int(rng.integers(3, 6))
            primary = int(perm36[j % 36])
            others = rng.choice(36, size=k_hit - 1, replace=False)
            cols = np.unique(np.append(others, primary))
            wts = rng.uniform(0.18, 0.65, size=len(cols))
            wts[cols == primary] = rng.uniform(0.55, 1.15)
            scale = rng.uniform(0.35, 1.55)
            view[t, j, cols] = wts * scale
    return view


def make_scored_case(regime_id: int, case_idx: int, rng: np.random.Generator) -> tuple[dict, np.ndarray, np.ndarray]:
    """Generate one scored phantom and its ground-truth (F_true, H_true)."""
    D_pool = [40, 48, 56, 64] if regime_id == 4 else [24, 32, 40, 48, 56, 64]
    D = int(rng.choice(D_pool))
    N = int(rng.integers(64, 93))

    # 1. Drainage model, scans, calibration, and tau
    for _ in range(100):
        if regime_id == 0:
            base_i = rng.uniform([0.22, 0.36, 0.14, 0.06, 0.25, 0.30, 0.18],
                                 [0.45, 0.62, 0.30, 0.14, 0.48, 0.52, 0.35])
            base_c = rng.uniform([0.05, 0.09, 0.04, 0.02, 0.12, 0.15, 0.10],
                                 [0.15, 0.24, 0.12, 0.07, 0.26, 0.30, 0.20])
        elif regime_id in (1, 5):
            base_i = rng.uniform([0.18, 0.30, 0.12, 0.05, 0.22, 0.28, 0.16],
                                 [0.40, 0.56, 0.26, 0.13, 0.44, 0.48, 0.32])
            base_c = rng.uniform([0.12, 0.22, 0.09, 0.04, 0.18, 0.24, 0.14],
                                 [0.32, 0.46, 0.22, 0.11, 0.36, 0.42, 0.28])
        else:
            base_i = rng.uniform([0.16, 0.28, 0.12, 0.05, 0.20, 0.26, 0.15],
                                 [0.42, 0.58, 0.28, 0.14, 0.46, 0.50, 0.34])
            base_c = rng.uniform([0.08, 0.14, 0.06, 0.03, 0.14, 0.20, 0.12],
                                 [0.26, 0.38, 0.18, 0.10, 0.32, 0.38, 0.26])
        mu = np.stack([base_i, base_c], axis=0)
        logit_mu = np.log(mu / (1.0 - mu))
        shared = rng.normal(0.0, 0.22, size=(D, 1, 1))
        indiv = rng.normal(0.0, 0.25, size=(D, 2, 7))
        theta = np.clip(1.0 / (1.0 + np.exp(-(logit_mu[None, :, :] + shared + indiv))), 1e-3, 1.0 - 1e-3)

        if regime_id == 2:
            spec0 = rng.uniform(0.70, 0.88, size=8)
            sens0 = rng.uniform(0.68, 0.86, size=8)
            spec1 = rng.uniform(0.78, 0.94, size=8)
            sens1 = rng.uniform(0.62, 0.82, size=8)
        else:
            spec0 = rng.uniform(0.80, 0.94, size=8)
            sens0 = rng.uniform(0.74, 0.90, size=8)
            spec1 = rng.uniform(0.82, 0.95, size=8)
            sens1 = rng.uniform(0.70, 0.88, size=8)
        cal_base = np.stack(
            [np.stack([spec0, sens0], axis=-1), np.stack([spec1, sens1], axis=-1)],
            axis=0,
        )
        lcal = np.log(cal_base / (1.0 - cal_base))
        cal = np.clip(1.0 / (1.0 + np.exp(-(lcal[None, ...] + rng.normal(0.0, 0.15, size=(D, 2, 8, 2))))), 0.05, 0.995)

        pi0 = ref_unilateral_prior(theta[0, 0])
        pc0 = ref_unilateral_prior(theta[0, 1])
        si = int(rng.choice(16, p=pi0))
        sc = int(rng.choice(16, p=pc0))
        true_bits = [(si >> (3 - j)) & 1 for j in range(4)] + [(sc >> (3 - j)) & 1 for j in range(4)]
        scans = np.zeros((2, 8), dtype=np.int64)
        miss_rate = 0.28 if regime_id == 2 else 0.12
        for m in range(2):
            for lvl in range(8):
                if rng.random() < miss_rate:
                    scans[m, lvl] = -1
                elif true_bits[lvl] == 1:
                    scans[m, lvl] = 1 if rng.random() < cal_base[m, lvl, 1] else 0
                else:
                    scans[m, lvl] = 0 if rng.random() < cal_base[m, lvl, 0] else 1
        if regime_id == 2:
            dl = int(rng.integers(0, 8))
            scans[0, dl] = 1
            scans[1, dl] = 0

        post, miss = ref_assess(theta, scans, cal)
        p = marginal_involvement(post)
        pos_mask = 0
        for lvl in range(8):
            if scans[0, lvl] == 1 or scans[1, lvl] == 1:
                pos_mask |= 1 << (7 - lvl)
        pos_cnt = bin(pos_mask).count("1")
        if pos_cnt > 4:
            continue

        q975 = np.array([linear_percentile_975(miss[:, f]) for f in range(256)], dtype=np.float64)
        good_tau = None
        K_final = 3
        for K_tgt in rng.permutation([3, 4, 2, 5]):
            K_tgt = int(K_tgt)
            if K_tgt < pos_cnt or K_tgt > 5:
                continue
            cand_k = [f for f in range(256) if (f & pos_mask) == pos_mask and bin(f).count("1") == K_tgt]
            cand_km1 = [f for f in range(256) if (f & pos_mask) == pos_mask and bin(f).count("1") == K_tgt - 1]
            if not cand_k:
                continue
            best_k = min(q975[f] for f in cand_k)
            best_km1 = min((q975[f] for f in cand_km1), default=1.0)
            if best_k < 0.35 and best_km1 > best_k + 0.015:
                lo_t = best_k + 0.004
                hi_t = min(best_km1 - 0.004, best_k + 0.06, 0.40)
                if hi_t > lo_t:
                    tau_try = float(rng.uniform(lo_t, hi_t))
                    if np.min(np.abs(q975 - tau_try)) > 1e-4:
                        E_try = [f for f in range(256) if (f & pos_mask) == pos_mask and q975[f] < tau_try]
                        K_actual = max(1, min(bin(f).count("1") for f in E_try))
                        R_actual = min(
                            sum(p[i] for i in range(8) if not ((f >> (7 - i)) & 1))
                            for f in E_try if bin(f).count("1") <= K_actual
                        )
                        if 2 <= K_actual <= 5 and R_actual >= 0.03:
                            good_tau = tau_try
                            K_final = K_actual
                            break
        if good_tau is not None:
            tau = good_tau
            break
    else:
        raise RuntimeError(f"Failed to sample valid drainage case for regime={regime_id}, idx={case_idx}")

    # 2. Latent functional reserve F and blood-pool H (3, 12), normalized to mean 1 per organ
    F_canon = np.empty((3, 12), dtype=np.float64)
    H_canon = np.empty((3, 12), dtype=np.float64)
    for g in range(3):
        c0 = rng.uniform(0.11, 0.19, size=4)
        c1 = rng.uniform(0.62, 0.90, size=4)
        c2 = rng.uniform(1.80, 2.40, size=4)
        fg = np.concatenate([c0, c1, c2])
        fg /= fg.mean()
        F_canon[g] = fg

        if regime_id == 1:
            mode = "neg"
        else:
            mode = "neg" if (g != (case_idx % 3)) else ("pos" if rng.random() < 0.5 else "neg")
        if mode == "neg":
            h0 = rng.uniform(1.75, 2.45, size=4)
            h1 = rng.uniform(0.60, 0.95, size=4)
            h2 = rng.uniform(0.10, 0.25, size=4)
        else:
            h0 = rng.uniform(0.12, 0.28, size=4)
            h1 = rng.uniform(0.65, 1.00, size=4)
            h2 = rng.uniform(1.70, 2.40, size=4)
        hg = np.concatenate([h0, h1, h2])
        hg /= hg.mean()
        H_canon[g] = hg

    perms = [rng.permutation(12) for _ in range(3)]
    F_true = np.stack([F_canon[g, perms[g]] for g in range(3)], axis=0)
    H_true = np.stack([H_canon[g, perms[g]] for g in range(3)], axis=0)
    inv_perms = [np.argsort(perms[g]) for g in range(3)]
    cluster_idx = [[inv_perms[g][4 * c : 4 * (c + 1)] for c in range(3)] for g in range(3)]

    # 3. Dynamic functional scan
    if regime_id == 1:
        wash = np.linspace(2.48, 1.95, 8) + rng.uniform(-0.015, 0.015, size=8)
    elif regime_id == 5:
        wash = np.linspace(2.52, 1.93, 8) + rng.uniform(-0.015, 0.015, size=8)
    else:
        wash = np.linspace(2.58, 1.91, 8) + rng.uniform(-0.015, 0.015, size=8)
    wash = np.clip(wash, 1.90, 2.60).astype(np.float64)

    view = _make_view_matrix(rng, N)

    gain = rng.uniform(0.52, 2.15, size=8)
    bias = rng.uniform(-0.48, 0.58, size=8)
    if regime_id == 0:
        gain = np.where(np.arange(8) % 2 == 0, rng.uniform(0.48, 0.92, 8), rng.uniform(1.48, 2.18, 8))
        bias = np.where(np.arange(8) % 2 == 0, rng.uniform(-0.48, -0.15, 8), rng.uniform(0.20, 0.58, 8))

    F_flat = F_true.reshape(36)
    H_flat = H_true.reshape(36)
    clean_sig = np.empty((8, N), dtype=np.float64)
    for t in range(8):
        clean_sig[t] = bias[t] + gain[t] * (view[t] @ (F_flat + wash[t] * H_flat))

    live = np.ones((8, N), dtype=np.float64)
    if regime_id == 2:
        for t in range(8):
            drop_n = int(rng.uniform(0.16, 0.22) * N)
            start = int(rng.integers(0, N - drop_n + 1))
            live[t, start : start + drop_n] = 0.0
    else:
        for t in range(8):
            drop_n = int(rng.uniform(0.05, 0.13) * N)
            if drop_n > 0:
                live[t, rng.choice(N, size=drop_n, replace=False)] = 0.0

    sigma = float(rng.uniform(0.007, 0.011) if regime_id in (1, 5) else rng.uniform(0.004, 0.009))
    noise = rng.normal(0.0, sigma, size=(8, N))

    art = np.zeros((8, N), dtype=np.float64)
    art_frac = float(rng.uniform(0.18, 0.23) if regime_id in (0, 5) else rng.uniform(0.12, 0.19))
    sig_scale = float(np.median(np.abs(clean_sig)) + 0.5)
    for t in range(8):
        live_idx = np.where(live[t] > 0.5)[0]
        n_art = max(1, int(round(art_frac * len(live_idx))))
        n_streak_bins = n_art // 2
        chosen: set[int] = set()
        tries = 0
        while len(chosen) < n_streak_bins and tries < 20:
            tries += 1
            slen = int(rng.integers(3, 7))
            pos = int(rng.integers(0, max(1, len(live_idx) - slen + 1)))
            seg = live_idx[pos : pos + slen]
            sign = 1.0 if rng.random() < 0.5 else -1.0
            mag = min(float(sig_scale * (0.8 + abs(rng.standard_cauchy()) * 0.45)), sig_scale * 8.0)
            for j in seg:
                art[t, j] = sign * mag * rng.uniform(0.85, 1.15)
                chosen.add(int(j))
        rem = [int(j) for j in live_idx if int(j) not in chosen]
        n_iso = min(len(rem), max(0, n_art - len(chosen)))
        if n_iso > 0:
            for j in rng.choice(rem, size=n_iso, replace=False):
                sign = 1.0 if rng.random() < 0.5 else -1.0
                mag = min(float(sig_scale * (0.6 + abs(rng.standard_cauchy()) * 0.55)), sig_scale * 10.0)
                art[t, int(j)] = sign * mag

    signal = np.where(live > 0.5, clean_sig + noise + art, 0.0).astype(np.float64)

    # 4. Dose matrices calibrated for 17%-22% oracle headroom across ALL 6 regimes and ALL 5 metrics
    if regime_id in (3, 5):
        volume = float(np.clip(0.072 * K_final, 0.16, 0.40))
    else:
        volume = float(np.clip(0.082 * K_final, 0.18, 0.46))

    c_path = 0.120 if K_final <= 5 else 0.100
    c_bg = 0.0056

    tgt_cols: list[np.ndarray] = []
    org_cols: list[np.ndarray] = []
    crd_cols: list[np.ndarray] = []
    bth_cols: list[float] = []

    def add_beam(tgt_vec_3x24: np.ndarray, path_triple: tuple[int | None, ...],
                 org_scale: float, cord_3x4: np.ndarray, bath_val: float) -> None:
        oc = np.full((3, 3, 12), c_bg * org_scale, dtype=np.float64)
        for g in range(3):
            p_g = path_triple[g]
            if p_g is not None:
                idxs = cluster_idx[g][p_g]
                for s in range(3):
                    oc[s, g, idxs] = c_path * org_scale * rng.uniform(0.94, 1.06, size=4)
            else:
                oc[:, g, :] = 0.023 * org_scale * rng.uniform(0.90, 1.10, size=(3, 12))
        tgt_cols.append(tgt_vec_3x24)
        org_cols.append(oc)
        crd_cols.append(cord_3x4)
        bth_cols.append(bath_val)

    decoy_triples = [(1, 1, 1), (2, 2, 2), (0, 1, 2), (1, 0, 2), (2, 0, 1)]
    b_base = 1.18
    for lvl in range(8):
        # (a) Setup-robust (0,0,0) direct beam
        t_mat = np.zeros((3, 24), dtype=np.float64)
        t_mat[:, 3 * lvl : 3 * (lvl + 1)] = rng.uniform(0.99, 1.03, size=(3, 3))
        if regime_id in (3, 5):
            t_mat[1, 3 * lvl] = rng.uniform(0.95, 0.98)
            t_mat[2, 3 * lvl + 2] = rng.uniform(0.95, 0.98)
        add_beam(t_mat, (0, 0, 0), 1.00, rng.uniform(0.025, 0.065, size=(3, 4)),
                 float(rng.uniform(b_base - 0.02, b_base + 0.03)))

        # (b) Setup-skewed pair on (0,0,0) in setup-sensitive / overlap / coupled regimes
        if regime_id in (3, 4, 5):
            for sign in (0, 1):
                ts = np.zeros((3, 24), dtype=np.float64)
                ts[0, 3 * lvl : 3 * (lvl + 1)] = rng.uniform(0.99, 1.03, size=3)
                if sign == 0:
                    ts[1, 3 * lvl : 3 * (lvl + 1)] = rng.uniform(1.06, 1.11, size=3)
                    ts[2, 3 * lvl : 3 * (lvl + 1)] = rng.uniform(0.76, 0.82, size=3)
                else:
                    ts[1, 3 * lvl : 3 * (lvl + 1)] = rng.uniform(0.76, 0.82, size=3)
                    ts[2, 3 * lvl : 3 * (lvl + 1)] = rng.uniform(1.06, 1.11, size=3)
                add_beam(ts, (0, 0, 0), 1.00, rng.uniform(0.025, 0.06, size=(3, 4)),
                         float(rng.uniform(b_base - 0.02, b_base + 0.01)))

        # (c) Decoy pathway beams (slightly cheaper bath & unweighted organ -> traps uniform-F / wrong-F)
        for tr in decoy_triples:
            td = np.zeros((3, 24), dtype=np.float64)
            td[:, 3 * lvl : 3 * (lvl + 1)] = rng.uniform(0.99, 1.04, size=(3, 3))
            add_beam(td, tr, 0.92, rng.uniform(0.02, 0.055, size=(3, 4)),
                     float(rng.uniform(b_base - 0.10, b_base - 0.05)))

        # (d) Cord-trap beam (low bath/organ, violates cord across setups if overused)
        tc = np.zeros((3, 24), dtype=np.float64)
        tc[:, 3 * lvl : 3 * (lvl + 1)] = rng.uniform(1.00, 1.05, size=(3, 3))
        cc = rng.uniform(0.04, 0.10, size=(3, 4))
        cc[1 if lvl % 2 == 0 else 2, lvl % 4] = rng.uniform(0.48, 0.63)
        add_beam(tc, (0, 0, 0), 0.84, cc, float(rng.uniform(b_base - 0.18, b_base - 0.13)))

        # (e) High-bath detour beam (stays safely below volume on all 12 subregions)
        t_det = np.zeros((3, 24), dtype=np.float64)
        t_det[:, 3 * lvl : 3 * (lvl + 1)] = rng.uniform(0.99, 1.03, size=(3, 3))
        add_beam(t_det, (None, None, None), 1.00, rng.uniform(0.02, 0.05, size=(3, 4)),
                 float(rng.uniform(1.92, 2.12)))

    # Realistic anatomical cross-dose beams (adjacent levels + bilateral mid-neck)
    pairs = [
        (0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2),
        (4, 5), (5, 4), (5, 6), (6, 5), (6, 7), (7, 6),
        (1, 5), (5, 1), (2, 6), (6, 2),
    ]
    for la, lb in pairs:
        tx = np.zeros((3, 24), dtype=np.float64)
        tx[:, 3 * la : 3 * (la + 1)] = rng.uniform(0.99, 1.03, size=(3, 3))
        if regime_id == 4:
            xdose = rng.uniform(0.32, 0.40)
        elif regime_id == 3:
            xdose = rng.uniform(0.28, 0.36)
        else:
            xdose = rng.uniform(0.25, 0.33)
        tx[:, 3 * lb : 3 * (lb + 1)] = xdose * rng.uniform(0.96, 1.04, size=(3, 3))
        add_beam(tx, (0, 0, 0), 1.01, rng.uniform(0.025, 0.07, size=(3, 4)),
                 float(rng.uniform(b_base + 0.01, b_base + 0.06)))

        dec_tr = (1, 2, 1) if (la + lb) % 2 == 0 else (2, 1, 2)
        add_beam(tx.copy(), dec_tr, 0.93, rng.uniform(0.02, 0.06, size=(3, 4)),
                 float(rng.uniform(b_base - 0.06, b_base - 0.01)))

    B = len(bth_cols)
    bperm = rng.permutation(B)
    case = dict(
        theta=theta.astype(np.float64),
        scans=scans.astype(np.int64),
        cal=cal.astype(np.float64),
        tau=float(tau),
        target=np.stack(tgt_cols, axis=-1)[:, :, bperm].astype(np.float64),
        organ=np.stack(org_cols, axis=-1)[:, :, :, bperm].astype(np.float64),
        cord=np.stack(crd_cols, axis=-1)[:, :, bperm].astype(np.float64),
        bath=np.array(bth_cols, dtype=np.float64)[bperm],
        volume=float(volume),
        view=view.astype(np.float64),
        wash=wash.astype(np.float64),
        signal=signal.astype(np.float64),
        live=live.astype(np.float64),
    )
    return case, F_true, H_true


def _simple_boundary_dose(rng: np.random.Generator, B: int, volume: float = 0.50,
                          tight_dvh: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct feasible (target, organ, cord, bath) for boundary cases."""
    assert B >= 8
    target = np.zeros((3, 24, B), dtype=np.float64)
    organ = np.full((3, 3, 12, B), 0.008, dtype=np.float64)
    cord = np.full((3, 4, B), 0.02, dtype=np.float64)
    bath = np.ones(B, dtype=np.float64)

    for b in range(B):
        lvl = b % 8
        target[:, 3 * lvl : 3 * (lvl + 1), b] = 1.0
        bath[b] = 1.0 + 0.05 * (b // 8)
        if tight_dvh:
            # First 4 subregions receive 0.11 per beam (up to 0.88 <= 0.95 for all 8 levels),
            # other 8 subregions stay <= 0.004 * 8 = 0.032 <= volume=0.05.
            organ[:, :, :, b] = 0.004
            organ[:, :, :4, b] = 0.105
            cord[:, :, b] = 0.078  # 8 * 0.078 = 0.624 <= 0.65
            target[:, 3 * lvl : 3 * (lvl + 1), b] = 0.72  # needs weight ~1.39 <= 1.5!
            target[1, 3 * lvl, b] = 0.91  # 1.39 * 0.91 = 1.265 <= 1.32!

    bperm = rng.permutation(B)
    return target[:, :, bperm], organ[:, :, :, bperm], cord[:, :, bperm], bath[bperm]


def _uniform_scan(rng: np.random.Generator, N: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    view = _make_view_matrix(rng, N)
    wash = np.linspace(2.4, 2.0, 8).astype(np.float64)
    live = np.ones((8, N), dtype=np.float64)
    signal = np.empty((8, N), dtype=np.float64)
    for t in range(8):
        signal[t] = 0.1 + 1.1 * (view[t] @ np.full(36, 1.0 + wash[t]))
    return view, wash, signal, live


def generate_boundary_cases() -> list[tuple[str, dict]]:
    """Generate 11 distinct unscored boundary phantoms per CONTRACT.md."""
    rng = np.random.default_rng(BOUNDARY_SEED)
    cases: list[tuple[str, dict]] = []

    # B00: Min edge dims D=1, B=8, N=36 (also repeated at the end for statelessness check)
    t0, o0, c0, b0 = _simple_boundary_dose(rng, B=8, volume=0.50)
    v0, w0, s0, l0 = _uniform_scan(rng, N=36)
    cases.append((
        "B00_min_dims",
        dict(
            theta=rng.uniform(0.10, 0.30, size=(1, 2, 7)).astype(np.float64),
            scans=np.array([[0, 1, 0, 0, 0, 0, 0, 0], [-1, 1, -1, 0, 0, -1, 0, 0]], dtype=np.int64),
            cal=np.full((1, 2, 8, 2), 0.85, dtype=np.float64),
            tau=0.15,
            target=t0, organ=o0, cord=c0, bath=b0, volume=0.50,
            view=v0, wash=w0, signal=s0, live=l0,
        ),
    ))

    # B01: Max edge dims D=64, B=192, N=96
    t1, o1, c1, b1 = _simple_boundary_dose(rng, B=192, volume=0.60)
    v1, w1, s1, l1 = _uniform_scan(rng, N=96)
    cases.append((
        "B01_max_dims",
        dict(
            theta=rng.uniform(0.08, 0.35, size=(64, 2, 7)).astype(np.float64),
            scans=np.array([[1, 1, 0, -1, 0, 1, 0, 0], [0, 1, 0, 0, -1, 0, 0, 0]], dtype=np.int64),
            cal=rng.uniform(0.75, 0.95, size=(64, 2, 8, 2)).astype(np.float64),
            tau=0.12,
            target=t1, organ=o1, cord=c1, bath=b1, volume=0.60,
            view=v1, wash=w1, signal=s1, live=l1,
        ),
    ))

    # B02: All unobserved scans (-1 everywhere)
    t2, o2, c2, b2 = _simple_boundary_dose(rng, B=24, volume=0.50)
    v2, w2, s2, l2 = _uniform_scan(rng, N=48)
    cases.append((
        "B02_all_unobserved",
        dict(
            theta=rng.uniform(0.10, 0.32, size=(12, 2, 7)).astype(np.float64),
            scans=np.full((2, 8), -1, dtype=np.int64),
            cal=rng.uniform(0.75, 0.92, size=(12, 2, 8, 2)).astype(np.float64),
            tau=0.15,
            target=t2, organ=o2, cord=c2, bath=b2, volume=0.50,
            view=v2, wash=w2, signal=s2, live=l2,
        ),
    ))

    # B03: All negative scans (0 everywhere)
    t3, o3, c3, b3 = _simple_boundary_dose(rng, B=24, volume=0.50)
    v3, w3, s3, l3 = _uniform_scan(rng, N=48)
    cases.append((
        "B03_all_negative",
        dict(
            theta=rng.uniform(0.02, 0.12, size=(16, 2, 7)).astype(np.float64),
            scans=np.zeros((2, 8), dtype=np.int64),
            cal=np.full((16, 2, 8, 2), 0.90, dtype=np.float64),
            tau=0.05,
            target=t3, organ=o3, cord=c3, bath=b3, volume=0.50,
            view=v3, wash=w3, signal=s3, live=l3,
        ),
    ))

    # B04: All positive scans (forces field == 255)
    t4, o4, c4, b4 = _simple_boundary_dose(rng, B=16, volume=0.80)
    v4, w4, s4, l4 = _uniform_scan(rng, N=40)
    cases.append((
        "B04_all_positive",
        dict(
            theta=rng.uniform(0.20, 0.50, size=(8, 2, 7)).astype(np.float64),
            scans=np.array([[1, 1, 1, 1, 0, 1, 1, 1], [0, 1, 0, 1, 1, 1, 0, 1]], dtype=np.int64),
            cal=rng.uniform(0.80, 0.95, size=(8, 2, 8, 2)).astype(np.float64),
            tau=0.01,
            target=t4, organ=o4, cord=c4, bath=b4, volume=0.80,
            view=v4, wash=w4, signal=s4, live=l4,
        ),
    ))

    # B05: Fully discordant scans with asymmetric modality calibration
    t5, o5, c5, b5 = _simple_boundary_dose(rng, B=24, volume=0.50)
    v5, w5, s5, l5 = _uniform_scan(rng, N=48)
    cal5 = np.empty((20, 2, 8, 2), dtype=np.float64)
    cal5[:, 0, :, 0] = 0.96  # Modality 0: high spec, low sens
    cal5[:, 0, :, 1] = 0.45
    cal5[:, 1, :, 0] = 0.55  # Modality 1: low spec, high sens
    cal5[:, 1, :, 1] = 0.95
    cases.append((
        "B05_discordant_asymmetric",
        dict(
            theta=rng.uniform(0.12, 0.40, size=(20, 2, 7)).astype(np.float64),
            scans=np.array([[1, 0, -1, 0, 0, 1, 0, -1], [0, 1, 0, -1, 1, 0, 0, 0]], dtype=np.int64),
            cal=cal5,
            tau=0.10,
            target=t5, organ=o5, cord=c5, bath=b5, volume=0.50,
            view=v5, wash=w5, signal=s5, live=l5,
        ),
    ))

    # B06: Extreme low probabilities (tests numerical precision, no 1-(1-eps) cancellation)
    t6, o6, c6, b6 = _simple_boundary_dose(rng, B=16, volume=0.50)
    v6, w6, s6, l6 = _uniform_scan(rng, N=40)
    cases.append((
        "B06_extreme_low_probs",
        dict(
            theta=rng.uniform(1e-4, 8e-4, size=(10, 2, 7)).astype(np.float64),
            scans=np.array([[0, 0, 0, 0, 0, 0, 0, 0], [0, 0, -1, 0, 0, 0, 0, -1]], dtype=np.int64),
            cal=np.full((10, 2, 8, 2), 0.999, dtype=np.float64),
            tau=1e-4,
            target=t6, organ=o6, cord=c6, bath=b6, volume=0.50,
            view=v6, wash=w6, signal=s6, live=l6,
        ),
    ))

    # B07: Extreme high probabilities (near 1)
    t7, o7, c7, b7 = _simple_boundary_dose(rng, B=16, volume=0.70)
    v7, w7, s7, l7 = _uniform_scan(rng, N=40)
    cases.append((
        "B07_extreme_high_probs",
        dict(
            theta=rng.uniform(0.96, 0.999, size=(10, 2, 7)).astype(np.float64),
            scans=np.array([[1, 1, -1, 0, 1, -1, 0, 0], [-1, 1, 1, 0, -1, 1, 0, 0]], dtype=np.int64),
            cal=np.full((10, 2, 8, 2), 0.995, dtype=np.float64),
            tau=0.95,
            target=t7, organ=o7, cord=c7, bath=b7, volume=0.70,
            view=v7, wash=w7, signal=s7, live=l7,
        ),
    ))

    # B08: Exact-index 97.5th percentile boundary (D=41 -> idx=39.0 exact), strict < tau check
    th8 = np.linspace(0.05, 0.45, 41)[:, None, None] * np.ones((1, 2, 7))
    sc8 = np.array([[0, 1, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0]], dtype=np.int64)
    cal8 = np.full((41, 2, 8, 2), 0.85, dtype=np.float64)
    _, m8 = ref_assess(th8, sc8, cal8)
    # Pick a mask f_tie with 3 bits including level 1 (bit 64), set tau = exact q975[f_tie]
    # so f_tie itself is strictly INELIGIBLE (q975 == tau, NOT < tau)!
    f_tie = 0b11100000
    tau8 = linear_percentile_975(m8[:, f_tie])
    t8, o8, c8, b8 = _simple_boundary_dose(rng, B=16, volume=0.50)
    v8, w8, s8, l8 = _uniform_scan(rng, N=40)
    cases.append((
        "B08_percentile_exact_strict",
        dict(
            theta=th8.astype(np.float64),
            scans=sc8, cal=cal8, tau=float(tau8),
            target=t8, organ=o8, cord=c8, bath=b8, volume=0.50,
            view=v8, wash=w8, signal=s8, live=l8,
        ),
    ))

    # B09: Linear-interpolation 97.5th percentile boundary (D=40 -> idx=38.025)
    th9 = np.linspace(0.04, 0.48, 40)[:, None, None] * np.ones((1, 2, 7))
    sc9 = np.array([[0, 1, 0, 0, 0, 0, 0, 0], [-1, 1, 0, 0, 0, 0, 0, -1]], dtype=np.int64)
    cal9 = np.full((40, 2, 8, 2), 0.84, dtype=np.float64)
    _, m9 = ref_assess(th9, sc9, cal9)
    f_interp = 0b11100000
    tau9 = linear_percentile_975(m9[:, f_interp]) + 1e-6  # just barely eligible under linear interp
    t9, o9, c9, b9 = _simple_boundary_dose(rng, B=16, volume=0.50)
    v9, w9, s9, l9 = _uniform_scan(rng, N=40)
    cases.append((
        "B09_percentile_interp",
        dict(
            theta=th9.astype(np.float64),
            scans=sc9, cal=cal9, tau=float(tau9),
            target=t9, organ=o9, cord=c9, bath=b9, volume=0.50,
            view=v9, wash=w9, signal=s9, live=l9,
        ),
    ))

    # B10: Tight volume=0.05 (exact 4 subregions > volume, 8 <= volume), cord ~0.62, weight ~1.39 <= 1.5
    t10, o10, c10, b10 = _simple_boundary_dose(rng, B=16, volume=0.05, tight_dvh=True)
    v10, w10, s10, l10 = _uniform_scan(rng, N=40)
    cases.append((
        "B10_tight_dvh_cord_weight",
        dict(
            theta=rng.uniform(0.15, 0.35, size=(6, 2, 7)).astype(np.float64),
            scans=np.array([[1, 1, 1, 0, 1, 1, 0, 0], [1, 1, 1, 0, 1, 1, 0, 0]], dtype=np.int64),
            cal=np.full((6, 2, 8, 2), 0.90, dtype=np.float64),
            tau=0.10,
            target=t10, organ=o10, cord=c10, bath=b10, volume=0.05,
            view=v10, wash=w10, signal=s10, live=l10,
        ),
    ))

    assert len(cases) == 11
    return cases


def generate_direct_evidence_cases() -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """Direct Unilateral.evidence test cases: (name, theta_side, findings(2,4), cal(2,4,2))."""
    rng = np.random.default_rng(EVIDENCE_SEED)
    out = []
    th = rng.uniform(0.05, 0.45, size=7).astype(np.float64)

    out.append(("ev_all_unobserved", th.copy(), np.full((2, 4), -1, dtype=np.int64),
                rng.uniform(0.6, 0.95, size=(2, 4, 2)).astype(np.float64)))
    out.append(("ev_all_negative", th.copy(), np.zeros((2, 4), dtype=np.int64),
                rng.uniform(0.65, 0.95, size=(2, 4, 2)).astype(np.float64)))
    out.append(("ev_all_positive", th.copy(), np.ones((2, 4), dtype=np.int64),
                rng.uniform(0.65, 0.95, size=(2, 4, 2)).astype(np.float64)))
    out.append(("ev_discordant_mixed", th.copy(),
                np.array([[1, 0, -1, 1], [0, 1, 0, -1]], dtype=np.int64),
                np.array([[[0.92, 0.61], [0.77, 0.88], [0.85, 0.72], [0.64, 0.94]],
                          [[0.58, 0.96], [0.91, 0.54], [0.73, 0.83], [0.88, 0.69]]], dtype=np.float64)))
    out.append(("ev_extreme_probs", th.copy(),
                np.array([[1, 0, 1, 0], [0, 0, 1, 1]], dtype=np.int64),
                np.array([[[0.9999, 0.0002], [0.0005, 0.9995], [0.999, 0.999], [0.001, 0.001]],
                          [[0.998, 0.997], [0.9999, 0.9998], [0.0003, 0.9997], [0.9995, 0.0004]]], dtype=np.float64)))
    return out


def generate_all_scored_regimes(n_per_regime: int = 40) -> dict[str, list[tuple[dict, np.ndarray, np.ndarray]]]:
    """Generate all 6 scored regimes deterministically (40 phantoms each = 240 total)."""
    out: dict[str, list[tuple[dict, np.ndarray, np.ndarray]]] = {}
    for r_id, name in enumerate(REGIME_NAMES):
        rng = np.random.default_rng(REGIME_SEEDS[r_id])
        out[name] = [make_scored_case(r_id, k, rng) for k in range(n_per_regime)]
    return out
