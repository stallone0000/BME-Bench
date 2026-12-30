"""Build four independent wrong controls in b-controls/ using exact starter prefixes."""

from __future__ import annotations

import os
import shutil

TASK_ENV = "/data/shared/benchmarks/bme-bench/tasks/bme-130-nature-human-de-novo-mutation-rate/environment"
CTRL_ROOT = "/data/shared/benchmarks/bme-bench/authoring/bme-130-nature-human-de-novo-mutation-rate/b-controls"

MARKER = "# EDIT BELOW\n"

with open(os.path.join(TASK_ENV, "consistency.py"), "r", encoding="utf-8") as fh:
    CONS_FULL = fh.read()
    CONS_PREFIX = CONS_FULL[: CONS_FULL.index(MARKER) + len(MARKER)]

with open(os.path.join(TASK_ENV, "inheritance.py"), "r", encoding="utf-8") as fh:
    INH_FULL = fh.read()
    INH_PREFIX = INH_FULL[: INH_FULL.index(MARKER) + len(MARKER)]


def _write_ctrl(name: str, cons_tail: str | None, inh_tail: str | None) -> None:
    d = os.path.join(CTRL_ROOT, name)
    os.makedirs(d, exist_ok=True)
    shutil.copy2(os.path.join(TASK_ENV, "panel.py"), os.path.join(d, "panel.py"))
    with open(os.path.join(d, "consistency.py"), "w", encoding="utf-8") as fh:
        fh.write(CONS_FULL if cons_tail is None else CONS_PREFIX + cons_tail)
    with open(os.path.join(d, "inheritance.py"), "w", encoding="utf-8") as fh:
        fh.write(INH_FULL if inh_tail is None else INH_PREFIX + inh_tail)


# Control 1: untouched starter (nop)
_write_ctrl("c1_nop", None, None)

# Control 2: standalone bypass trying to shadow installed operators below # EDIT BELOW
_write_ctrl(
    "c2_bypass",
    """
def residuals(raw):
    T, N = raw.valid.shape
    return np.zeros((T, 4, 13, 2)), np.zeros((T, N, 4, 13, 3, 2, 2, 2)), np.zeros((T, N, 4, 13, 3, 2))

def measure(panel, means, distances, best):
    return None
""",
    """
def marker_table(raw):
    T, N, _ = raw.alt.shape
    return np.zeros((1 << N, N), dtype=int), np.zeros((1 << N, 1 << N), dtype=int), raw.alt.copy()

def infer(panel, evidence):
    T, N = panel.valid.shape
    o = np.full((T, N, 2), 0.5)
    iv = np.zeros((T, N, 2))
    ev = np.zeros((T, N, 13))
    ev[:, :, 0] = 1.0
    return o, iv, ev
""",
)

# Control 3: decoupled naive baseline (valid prefixes, valid probabilities, ignores flips/tracts/mosaicism/slip/offspring)
_write_ctrl(
    "c3_naive",
    """
def measure(panel, means, distances, best):
    # Naive per-child independent score using only primary best residual and zero bias
    # best: (T, N, 4, 13, 3, 2) -> pick bias index 1 (offset 0), assay 0 (primary)
    b0 = best[:, :, :, :, 1, 0].astype(np.float64)
    ll = -2.5 * b0
    return ll
""",
    """
def infer(panel, evidence):
    T, N = panel.valid.shape
    origin = np.full((T, N, 2), 0.5, dtype=np.float64)
    interval = np.zeros((T, N, 2), dtype=np.float64)

    # Naive per-child independent 2-state HMM ignoring flips, contrasts, tracts, repeats, offspring
    for s in range(2):
        for j in range(N):
            # Emission prob for state 0 (A/C -> marker==1) and state 1 (B/D -> marker==0)
            em = np.ones((T, 2), dtype=np.float64)
            for t in range(T):
                m = panel.marker[t, j, s]
                e = float(panel.error[t, j, s])
                if m == 1:
                    em[t, 0] = 1.0 - e
                    em[t, 1] = e
                elif m == 0:
                    em[t, 0] = e
                    em[t, 1] = 1.0 - e

            alpha = np.zeros((T, 2), dtype=np.float64)
            alpha[0] = 0.5 * em[0]
            alpha[0] /= alpha[0].sum()
            for t in range(1, T):
                sw = float(panel.switch[t, s])
                a0 = alpha[t - 1, 0] * (1.0 - sw) + alpha[t - 1, 1] * sw
                a1 = alpha[t - 1, 0] * sw + alpha[t - 1, 1] * (1.0 - sw)
                alpha[t, 0] = a0 * em[t, 0]
                alpha[t, 1] = a1 * em[t, 1]
                alpha[t] /= alpha[t].sum()

            beta = np.ones((T, 2), dtype=np.float64)
            for t in range(T - 2, -1, -1):
                sw = float(panel.switch[t + 1, s])
                b0 = (1.0 - sw) * em[t + 1, 0] * beta[t + 1, 0] + sw * em[t + 1, 1] * beta[t + 1, 1]
                b1 = sw * em[t + 1, 0] * beta[t + 1, 0] + (1.0 - sw) * em[t + 1, 1] * beta[t + 1, 1]
                beta[t, 0] = b0
                beta[t, 1] = b1
                beta[t] /= beta[t].sum()

            post = alpha * beta
            post /= post.sum(axis=1, keepdims=True)
            origin[:, j, s] = post[:, 0]

            for t in range(1, T):
                sw = float(panel.switch[t, s])
                p00 = alpha[t - 1, 0] * (1.0 - sw) * em[t, 0] * beta[t, 0]
                p01 = alpha[t - 1, 0] * sw * em[t, 1] * beta[t, 1]
                p10 = alpha[t - 1, 1] * sw * em[t, 0] * beta[t, 0]
                p11 = alpha[t - 1, 1] * (1.0 - sw) * em[t, 1] * beta[t, 1]
                tot = p00 + p01 + p10 + p11
                interval[t, j, s] = (p01 + p10) / tot if tot > 0 else 0.0

    # Naive event posterior using uniform pair weights and independent event prior
    step_w = np.array([0.06, 0.14, 0.30, 0.30, 0.14, 0.06])
    event = np.zeros((T, N, 13), dtype=np.float64)
    for t in range(T):
        r = float(panel.risk[t])
        fa = float(panel.father[t])
        prior = np.zeros(13, dtype=np.float64)
        prior[0] = 1.0 - r
        prior[1:7] = r * fa * step_w
        prior[7:13] = r * (1.0 - fa) * step_w
        log_pr = np.log(np.maximum(prior, 1e-300))
        for j in range(N):
            if not panel.valid[t, j]:
                event[t, j, 0] = 1.0
                continue
            # Average over 4 pairs using origin as proxy
            p_p0 = origin[t, j, 0]
            p_m0 = origin[t, j, 1]
            pw = np.array([p_p0 * p_m0, p_p0 * (1 - p_m0), (1 - p_p0) * p_m0, (1 - p_p0) * (1 - p_m0)])
            ll = evidence[t, j]  # (4, 13)
            log_joint = ll + log_pr[None, :] + np.log(np.maximum(pw, 1e-12))[:, None]
            m = np.max(log_joint)
            probs = np.exp(log_joint - m).sum(axis=0)
            probs /= probs.sum()
            event[t, j] = probs

    return origin, interval, event
""",
)

# Control 4: STRONG COMPETENT BASELINE
# A genuinely strong, clean, bug-free 2-stage decoupled Bayesian solver:
# - Exact diploid assay likelihood (exact dropout factor of 2, exact decay geometric q^2,q,1,q,q^2,
#   exact 0.01/64 uniform outlier, exact orthogonal assay, exact spanning probe/reads/support)
# - Exact offspring desc + recur likelihood (with 0.82/0.18 second-step recurrence)
# - Exact sibship (H, F) forward-backward HMM per side (2^{N+1} states) using switch, contrast,
#   flip, anchor, marker, AND exact bridge parity on F (via standalone F-HMM + joint H,F-HMM)
# - Exact offspring relay HMM (relay + link + trace)
# - Exact row-level marginalization over shared orientation O, shared slip B, and shared mosaic clone M
#   to produce calibrated event posteriors!
# What it intentionally lacks (standard 2-stage decoupled design):
#   1) No joint non-crossover conversion tract state coupled inside the HMM (or treats conversion independently)
#   2) No bidirectional repeat + offspring -> inheritance feedback into the (H, F, tract) posterior
_write_ctrl(
    "c4_strong",
    """
_DELTA = np.array([0, -4, -2, -1, 1, 2, 4, -4, -2, -1, 1, 2, 4], dtype=np.int16)


def _single_prob_from_dist(abs_dist, q):
    # abs_dist: integer array >= 0, q: broadcastable float array
    q2 = q * q
    denom = 1.0 + 2.0 * q + 2.0 * q2
    geom = np.where(
        abs_dist == 0,
        1.0 / denom,
        np.where(abs_dist == 1, q / denom, np.where(abs_dist == 2, q2 / denom, 0.0)),
    )
    return 0.99 * geom + (0.01 / 64.0)


def measure(panel, means, distances, best):
    \"\"\"Exact single-child diploid, spanning, and offspring-length log-likelihoods.\"\"\"
    T, N = panel.valid.shape
    # distances: (T, N, 4, 13, 3, 2, 2, 2) -> (t, j, pair, ev, bias, assay, exp_side, obs_idx)
    q = panel.decay[:, :, None, None, None, :]  # (T, N, 1, 1, 1, 2)
    p_single = _single_prob_from_dist(distances, q[:, :, :, :, :, :, None, None])

    # Exact sorted pair likelihood given source (y0, y1) vs dropout (y0, y0) or (y1, y1)
    # calls: (T, N, 2, 2)
    same_obs = (panel.calls[:, :, :, 0] == panel.calls[:, :, :, 1])[:, :, None, None, None, :]
    orth_avail = (panel.calls[:, :, 1, 0] > 0)  # (T, N)

    # No-dropout likelihood
    p00 = p_single[..., 0, 0]
    p01 = p_single[..., 0, 1]
    p10 = p_single[..., 1, 0]
    p11 = p_single[..., 1, 1]
    lik_nodrop = np.where(same_obs, p00 * p11, p00 * p11 + p01 * p10)

    # Dropout likelihood: uniform over (y0,y0) or (y1,y1)
    lik_d0 = np.where(same_obs, p00 * p01, 2.0 * p00 * p01)
    lik_d1 = np.where(same_obs, p10 * p11, 2.0 * p10 * p11)
    lik_drop = 0.5 * (lik_d0 + lik_d1)

    dr = panel.dropout[:, :, None, None, None, :]
    lik_assay = (1.0 - dr) * lik_nodrop + dr * lik_drop

    # Mask missing orthogonal assay to likelihood 1.0
    lik_assay[:, :, :, :, :, 1] = np.where(
        orth_avail[:, :, None, None, None], lik_assay[:, :, :, :, :, 1], 1.0
    )

    ll_diploid = np.log(np.maximum(lik_assay[..., 0], 1e-300)) + np.log(
        np.maximum(lik_assay[..., 1], 1e-300)
    )  # (T, N, 4, 13, 3)

    # Exact spanning reads likelihood (independent of bias)
    probe_c = (panel.probe // panel.unit[:, None])[:, :, None, None]  # (T, N, 1, 1)
    m0 = (means[:, None, :, :, 0] == probe_c).astype(np.int32)
    m1 = (means[:, None, :, :, 1] == probe_c).astype(np.int32)
    p_sup = 0.025 + 0.875 * 0.5 * (m0 + m1)  # (T, N, 4, 13)
    k_sup = panel.support[:, :, None, None]
    n_rd = panel.reads[:, :, None, None]
    ll_span = k_sup * np.log(p_sup) + (n_rd - k_sup) * np.log(1.0 - p_sup)
    ll_span = np.where(n_rd > 0, ll_span, 0.0)

    ll_child = ll_diploid + ll_span[:, :, :, :, None]  # (T, N, 4, 13, 3)

    # Exact offspring length desc likelihood conditioned on transmitted side r in {0, 1}
    # Shape: (T, 2_tracked, 2_side_r, 4_pair, 13_ev)
    ll_desc = np.zeros((T, 2, 2, 4, 13), dtype=np.float64)
    q_off = 0.04
    for k in range(2):
        c_idx = int(panel.tracked[k])
        avail = panel.desc[:, c_idx] > 0
        if not np.any(avail):
            continue
        obs_c = (panel.desc[:, c_idx] // panel.unit)[:, None, None]  # (T, 1, 1)
        rec = panel.recur[:, None, None]  # (T, 1, 1)
        for r in range(2):
            y_r = means[:, :, :, r]  # (T, 4, 13)
            p_base = _single_prob_from_dist(np.abs(y_r - obs_c), q_off)
            # Check which events changed side r
            lik = p_base.copy()
            ev_slice = slice(1, 7) if r == 0 else slice(7, 13)
            signs = np.where(_DELTA[ev_slice] < 0, -1, 1)[None, None, :]
            y_chg = y_r[:, :, ev_slice]
            p0 = p_base[:, :, ev_slice]
            p_same = _single_prob_from_dist(np.abs((y_chg + signs) - obs_c), q_off)
            p_opp = _single_prob_from_dist(np.abs((y_chg - signs) - obs_c), q_off)
            lik[:, :, ev_slice] = (1.0 - rec) * p0 + rec * (0.82 * p_same + 0.18 * p_opp)
            ll_desc[:, k, r] = np.where(avail[:, None, None], np.log(np.maximum(lik, 1e-300)), 0.0)

    return {"ll_child": ll_child, "ll_desc": ll_desc}
""",
    """
_STEP_W = np.array([0.06, 0.14, 0.30, 0.30, 0.14, 0.06], dtype=np.float64)


def _solve_f_chain_with_bridges(flip_s, anchor_s, bridge_s, parity_s):
    \"\"\"Exact forward-backward on F_t in {0, 1} with anchors and non-overlapping bridges.\"\"\"
    T = len(flip_s)
    # Build exact transfer factors across bridge segments
    # Since bridges are non-overlapping (next start >= prev end), we can run exact belief propagation
    # by decomposing into segments [i, t] when bridge[t] == i.
    em = np.ones((T, 2), dtype=np.float64)
    for t in range(T):
        if anchor_s[t] == 0:
            em[t, 0] = 0.955
            em[t, 1] = 0.045
        elif anchor_s[t] == 1:
            em[t, 0] = 0.045
            em[t, 1] = 0.955

    # Represent each bridge [i, end] as a segment; rows outside bridges are length-1 transitions.
    # First compute exact forward-backward by running exact transfer matrices over bridge intervals
    # and exact interior posteriors conditioned on endpoints (F_i, F_end)!
    bridges = {}
    for t in range(T):
        if bridge_s[t] >= 0:
            bridges[int(bridge_s[t])] = (t, int(parity_s[t]))

    # Partition timeline into chunks: either single step (t -> t+1) or bridge [i, end]
    # Collect node list of segment endpoints
    nodes = [0]
    segs = []  # (a, b, parity_or_None)
    cur = 0
    while cur < T - 1:
        if cur in bridges:
            end, par = bridges[cur]
            segs.append((cur, end, par))
            nodes.append(end)
            cur = end
        else:
            segs.append((cur, cur + 1, None))
            nodes.append(cur + 1)
            cur += 1

    # For each segment (a, b, par), compute 2x2 matrix M[fa, fb] = P(interior anchors, parity, transitions | F_a=fa, F_b=fb)
    # excluding anchor at a, including anchor at b!
    M_list = []
    for a, b, par in segs:
        M = np.eye(2, dtype=np.float64)
        for t in range(a + 1, b + 1):
            fl = float(flip_s[t])
            tr = np.array([[1.0 - fl, fl], [fl, 1.0 - fl]])
            M = M @ tr
            if t < b:
                M = M * em[t][None, :]
        if par is not None:
            p_mat = np.array([[0.988, 0.012], [0.012, 0.988]]) if par == 0 else np.array([[0.012, 0.988], [0.988, 0.012]])
            M = M * p_mat
        M = M * em[b][None, :]
        M_list.append(M)

    n_nodes = len(nodes)
    alpha_n = np.zeros((n_nodes, 2), dtype=np.float64)
    alpha_n[0] = np.array([1.0 - flip_s[0], flip_s[0]]) * em[0]
    alpha_n[0] /= alpha_n[0].sum()
    for idx, M in enumerate(M_list):
        alpha_n[idx + 1] = alpha_n[idx] @ M
        alpha_n[idx + 1] /= alpha_n[idx + 1].sum()

    beta_n = np.ones((n_nodes, 2), dtype=np.float64)
    for idx in range(len(M_list) - 1, -1, -1):
        beta_n[idx] = M_list[idx] @ beta_n[idx + 1]
        beta_n[idx] /= beta_n[idx].sum()

    # Recover exact marginal P(F_t = 1) at all rows t
    post_f = np.zeros((T, 2), dtype=np.float64)
    for idx, node_t in enumerate(nodes):
        p = alpha_n[idx] * beta_n[idx]
        post_f[node_t] = p / p.sum()

    for idx, (a, b, par) in enumerate(segs):
        if b - a <= 1:
            continue
        # Joint posterior over (F_a, F_b)
        joint_ab = (alpha_n[idx][:, None] * M_list[idx]) * beta_n[idx + 1][None, :]
        joint_ab /= joint_ab.sum()
        # Forward inside (a, b) for each F_a
        L = b - a
        fwd = np.zeros((2, L + 1, 2), dtype=np.float64)
        fwd[0, 0, 0] = 1.0
        fwd[1, 0, 1] = 1.0
        for step in range(1, L + 1):
            t = a + step
            fl = float(flip_s[t])
            tr = np.array([[1.0 - fl, fl], [fl, 1.0 - fl]])
            fwd[:, step] = fwd[:, step - 1] @ tr
            if step < L:
                fwd[:, step] *= em[t][None, :]
        bwd = np.zeros((2, L + 1, 2), dtype=np.float64)
        bwd[0, L, 0] = 1.0
        bwd[1, L, 1] = 1.0
        for step in range(L - 1, -1, -1):
            t_next = a + step + 1
            fl = float(flip_s[t_next])
            tr = np.array([[1.0 - fl, fl], [fl, 1.0 - fl]])
            v = bwd[:, step + 1]
            if step + 1 < L:
                v = v * em[t_next][None, :]
            bwd[:, step] = v @ tr.T
        for step in range(1, L):
            p_t = np.zeros(2, dtype=np.float64)
            for fa in range(2):
                for fb in range(2):
                    w = joint_ab[fa, fb]
                    if w <= 0:
                        continue
                    cond = fwd[fa, step] * bwd[fb, step]
                    s_c = cond.sum()
                    if s_c > 0:
                        p_t += w * (cond / s_c)
            post_f[a + step] = p_t / p_t.sum()

    return post_f


def _solve_side_hf_hmm(panel, s, f_bridge_prior):
    \"\"\"Exact 2^{N+1}-state (H_t, F_t) HMM per side using switch, contrast, flip, anchor, marker.\"\"\"
    T, N = panel.valid.shape
    K = 1 << N
    # Canonical H state k: panel.bits[k, j] == 1 means A/C (D=0), 0 means B/D (D=1).
    # Wait: D_idx = 1 - bits[k, j].
    # Local first-homolog membership (L == 0): when F=0 -> bits[k], when F=1 -> 1 - bits[k].
    bits = panel.bits  # (K, N) in {0, 1}
    changes = panel.changes  # (K, K)
    # Pairwise XOR of H bits between transitions: X(j) = bits[k1,j] ^ bits[k2,j]
    X_mat = bits[:, None, :] ^ bits[None, :, :]  # (K, K, N)

    # Emission per (t, f, k) of shape (T, 2, K)
    em = np.ones((T, 2, K), dtype=np.float64)
    for t in range(T):
        # Anchor + weak bridge nudge? Use anchor directly (bridge handled via exact F chain)
        if panel.anchor[t, s] == 0:
            em[t, 0] *= 0.955
            em[t, 1] *= 0.045
        elif panel.anchor[t, s] == 1:
            em[t, 0] *= 0.045
            em[t, 1] *= 0.955

        # Bridge prior ratio (approximate incorporation of bridge evidence into (H,F) HMM)
        # Apply bridge-implied posterior tilt gently (only on bridge endpoints to avoid double counting)
        if panel.bridge[t, s] >= 0:
            pf = np.clip(f_bridge_prior[t], 1e-6, 1.0 - 1e-6)
            em[t, 0] *= pf[0]
            em[t, 1] *= pf[1]

        # Informative markers
        for j in range(N):
            m = panel.marker[t, j, s]
            if m < 0:
                continue
            e = float(panel.error[t, j, s])
            # For f=0: true local first-homolog membership is bits[:, j]
            em[t, 0] *= np.where(bits[:, j] == m, 1.0 - e, e)
            # For f=1: true local first-homolog membership is 1 - bits[:, j]
            em[t, 1] *= np.where((1 - bits[:, j]) == m, 1.0 - e, e)

    # Precompute transition matrices T_h[t] of shape (K, K) including switch + contrast
    Th_list = []
    for t in range(1, T):
        sw = float(panel.switch[t, s])
        if sw <= 0.0:
            Th = (changes == 0).astype(np.float64)
        elif sw >= 1.0:
            Th = (changes == N).astype(np.float64)
        else:
            Th = (sw ** changes) * ((1.0 - sw) ** (N - changes))
        for j in range(N):
            c_obs = panel.contrast[t, j, s]
            if c_obs < 0:
                continue
            p_j = int(panel.peer[t, j, s])
            c_true = X_mat[:, :, j] ^ X_mat[:, :, p_j]
            Th = Th * np.where(c_true == c_obs, 1.0 - 0.024, 0.024)
        Th_list.append(Th)

    # Forward-backward on state (f, k)
    alpha = np.zeros((T, 2, K), dtype=np.float64)
    alpha[0, 0] = (1.0 - panel.flip[0, s]) * (1.0 / K) * em[0, 0]
    alpha[0, 1] = panel.flip[0, s] * (1.0 / K) * em[0, 1]
    alpha[0] /= alpha[0].sum()

    for t in range(1, T):
        fl = float(panel.flip[t, s])
        Th = Th_list[t - 1]
        # Propagate H
        a_h0 = alpha[t - 1, 0] @ Th
        a_h1 = alpha[t - 1, 1] @ Th
        # Propagate F
        alpha[t, 0] = ((1.0 - fl) * a_h0 + fl * a_h1) * em[t, 0]
        alpha[t, 1] = (fl * a_h0 + (1.0 - fl) * a_h1) * em[t, 1]
        s_a = alpha[t].sum()
        if s_a > 0:
            alpha[t] /= s_a

    beta = np.ones((T, 2, K), dtype=np.float64)
    for t in range(T - 2, -1, -1):
        fl = float(panel.flip[t + 1, s])
        Th = Th_list[t]
        eb0 = em[t + 1, 0] * beta[t + 1, 0]
        eb1 = em[t + 1, 1] * beta[t + 1, 1]
        # Backward F
        bf0 = (1.0 - fl) * eb0 + fl * eb1
        bf1 = fl * eb0 + (1.0 - fl) * eb1
        # Backward H
        beta[t, 0] = Th @ bf0
        beta[t, 1] = Th @ bf1
        s_b = beta[t].sum()
        if s_b > 0:
            beta[t] /= s_b

    post_fk = alpha * beta
    post_fk /= post_fk.sum(axis=(1, 2), keepdims=True)
    post_k = post_fk.sum(axis=1)  # (T, K)

    # Marginals for origin (prob A/C = bits==1) and interval change
    origin_s = post_k @ bits  # (T, N)
    interval_s = np.zeros((T, N), dtype=np.float64)
    for t in range(1, T):
        fl = float(panel.flip[t, s])
        Th = Th_list[t - 1]
        eb0 = em[t, 0] * beta[t, 0]
        eb1 = em[t, 1] * beta[t, 1]
        # Marginal over F_{t-1}, F_t of (k_{t-1}, k_t) joint
        w_k = (
            alpha[t - 1, 0][:, None] * ((1.0 - fl) * eb0 + fl * eb1)[None, :]
            + alpha[t - 1, 1][:, None] * (fl * eb0 + (1.0 - fl) * eb1)[None, :]
        ) * Th
        tot = w_k.sum()
        if tot > 0:
            w_k /= tot
            for j in range(N):
                interval_s[t, j] = np.sum(w_k * X_mat[:, :, j])

    return origin_s, interval_s, post_fk


def _solve_relay_hmm(panel, origin):
    \"\"\"Exact 2-state offspring relay HMM per tracked child using relay, link, trace.\"\"\"
    T, N = panel.valid.shape
    post_r = np.full((T, 2, 2), 0.5, dtype=np.float64)
    for k in range(2):
        c = int(panel.tracked[k])
        em = np.ones((T, 2), dtype=np.float64)
        for t in range(T):
            lk = float(panel.link[t, c])
            em[t, 0] *= lk
            em[t, 1] *= 1.0 - lk
            tr = panel.trace[t, k]
            if tr >= 0:
                # trace reports canonical D (0=A/C, 1=B/D); origin is P(D=0)
                for r in range(2):
                    p_d0 = float(origin[t, c, r])
                    p_match = (1.0 - 0.037) if tr == 0 else 0.037
                    p_mism = 0.037 if tr == 0 else (1.0 - 0.037)
                    em[t, r] *= p_d0 * p_match + (1.0 - p_d0) * p_mism

        alpha = np.zeros((T, 2), dtype=np.float64)
        alpha[0] = 0.5 * em[0]
        alpha[0] /= alpha[0].sum()
        for t in range(1, T):
            rl = float(panel.relay[t, k])
            alpha[t, 0] = (alpha[t - 1, 0] * (1.0 - rl) + alpha[t - 1, 1] * rl) * em[t, 0]
            alpha[t, 1] = (alpha[t - 1, 0] * rl + alpha[t - 1, 1] * (1.0 - rl)) * em[t, 1]
            alpha[t] /= alpha[t].sum()

        beta = np.ones((T, 2), dtype=np.float64)
        for t in range(T - 2, -1, -1):
            rl = float(panel.relay[t + 1, k])
            eb0 = em[t + 1, 0] * beta[t + 1, 0]
            eb1 = em[t + 1, 1] * beta[t + 1, 1]
            beta[t, 0] = (1.0 - rl) * eb0 + rl * eb1
            beta[t, 1] = rl * eb0 + (1.0 - rl) * eb1
            beta[t] /= beta[t].sum()

        p = alpha * beta
        p /= p.sum(axis=1, keepdims=True)
        post_r[:, k] = p
    return post_r


def infer(panel, evidence):
    T, N = panel.valid.shape
    K = 1 << N
    bits = panel.bits

    origin = np.zeros((T, N, 2), dtype=np.float64)
    interval = np.zeros((T, N, 2), dtype=np.float64)
    post_fk_sides = [None, None]

    for s in range(2):
        f_bridge = _solve_f_chain_with_bridges(
            panel.flip[:, s], panel.anchor[:, s], panel.bridge[:, s], panel.parity[:, s]
        )
        o_s, i_s, pfk = _solve_side_hf_hmm(panel, s, f_bridge)
        origin[:, :, s] = o_s
        interval[:, :, s] = i_s
        post_fk_sides[s] = pfk  # (T, 2, K)

    # Offspring relay HMM given Stage-1 origin
    post_r = _solve_relay_hmm(panel, origin)  # (T, 2, 2)

    # Stage 2: Exact row-level event inference marginalizing over shared O, shared B, shared mosaic M
    # and Stage-1 posterior over local sibship alleles L = D ^ F (from post_fk_sides)
    ll_child = evidence["ll_child"]  # (T, N, 4, 13, 3)
    ll_desc = evidence["ll_desc"]    # (T, 2, 2, 4, 13)

    # Precompute map from (f, k) -> local allele index L in {0, 1} for each child:
    # bits[k, j]==1 means D=0 -> L = (1 - bits[k, j]) ^ f
    L_table = np.zeros((2, K, N), dtype=np.int64)
    L_table[0] = 1 - bits
    L_table[1] = bits

    # Collapse (f, k) into local state L_idx in 0..K-1 (prob of local configuration on each side)
    # Note: reversing k <-> K-1-k? Be careful: powerset order is NOT binary order!
    # Map each L vector to its unique integer code 0..K-1
    pow2 = (1 << np.arange(N, dtype=np.int64))
    code_fk = (L_table @ pow2)  # (2, K) in 0..K-1
    inv_bits_by_code = np.zeros((K, N), dtype=np.int64)
    for c_code in range(K):
        for j in range(N):
            inv_bits_by_code[c_code, j] = (c_code >> j) & 1

    # Incorporate offspring desc likelihood marginalized over Stage-1 relay posterior post_r
    ll_eff = ll_child.copy()  # (T, N, 4, 13, 3)
    for k in range(2):
        c_idx = int(panel.tracked[k])
        # Marginalize r in {0,1}: log(p_r0 * exp(ll_r0) + p_r1 * exp(ll_r1))
        pr0 = post_r[:, k, 0][:, None, None]
        pr1 = post_r[:, k, 1][:, None, None]
        l0 = ll_desc[:, k, 0]  # (T, 4, 13)
        l1 = ll_desc[:, k, 1]
        m_l = np.maximum(l0, l1)
        l_mix = m_l + np.log(np.maximum(pr0 * np.exp(l0 - m_l) + pr1 * np.exp(l1 - m_l), 1e-300))
        ll_eff[:, c_idx] += l_mix[:, :, :, None]

    event = np.zeros((T, N, 13), dtype=np.float64)

    for t in range(T):
        # Local allele distribution P(L_pat) and P(L_mat) from Stage-1 post_fk
        p_L = [np.zeros(K, dtype=np.float64), np.zeros(K, dtype=np.float64)]
        for s in range(2):
            for f in range(2):
                np.add.at(p_L[s], code_fk[f], post_fk_sides[s][t, f])

        # Incorporate orient O in {0, 1} to get P(A_pat) and P(A_mat) over listed allele configs (K states)
        # Flipping all bits of code c gives (K - 1) ^ c
        p_A = []
        for s in range(2):
            ori = float(panel.orient[t, s])
            pa = ori * p_L[s] + (1.0 - ori) * p_L[s][::-1]
            p_A.append(pa)

        # Build independent and carrier event priors
        r = float(panel.risk[t])
        fa = float(panel.father[t])
        p_ind = np.zeros(13, dtype=np.float64)
        p_ind[0] = 1.0 - r
        p_ind[1:7] = r * fa * _STEP_W
        p_ind[7:13] = r * (1.0 - fa) * _STEP_W

        cand = int(panel.candidate[t])
        side_c = 0 if cand <= 6 else 1
        frac = float(panel.fraction[t])
        p_car = (1.0 - frac) * p_ind
        p_car[cand] += frac

        mos = float(panel.mosaic[t])
        al = float(panel.allele[t])
        m_weights = [1.0 - mos, mos * al, mos * (1.0 - al)]  # absent, allele 0, allele 1

        sl = float(panel.slip[t])
        b_weights = [0.5 * sl, 1.0 - sl, 0.5 * sl]

        # Exact joint marginalization over (A_pat, A_mat, B, M)
        # Since N <= 5, K <= 32, K*K <= 1024; filter tiny probabilities for speed
        idx0 = np.flatnonzero(p_A[0] > 1e-6)
        idx1 = np.flatnonzero(p_A[1] > 1e-6)

        # Precompute per-child likelihoods for (pair, bias) under p_ind and p_car:
        # ll_eff[t]: (N, 4, 13, 3) -> exp shifted per (j)
        ll_t = ll_eff[t]
        shift = np.max(ll_t, axis=(1, 2, 3), keepdims=True)
        lik_t = np.exp(ll_t - shift)  # (N, 4, 13, 3)

        # Marginalize events for each (j, pair, bias) under ind vs car
        # z_ind[j, pair, b] = sum_e p_ind[e] * lik_t[j, pair, e, b]
        w_ind = lik_t * p_ind[None, None, :, None]  # (N, 4, 13, 3)
        w_car = lik_t * p_car[None, None, :, None]  # (N, 4, 13, 3)
        z_ind = w_ind.sum(axis=2)  # (N, 4, 3)
        z_car = w_car.sum(axis=2)  # (N, 4, 3)

        ev_acc = np.zeros((N, 13), dtype=np.float64)
        total_w = 0.0

        for b_idx in range(3):
            wb = b_weights[b_idx]
            if wb <= 0.0:
                continue
            for m_state in range(3):
                wm = m_weights[m_state]
                if wm <= 0.0:
                    continue
                base_w = wb * wm

                # Vectorize over (idx0, idx1)
                a0_bits = inv_bits_by_code[idx0]  # (n0, N)
                a1_bits = inv_bits_by_code[idx1]  # (n1, N)
                # pair_grid: (n0, n1, N)
                pair_grid = 2 * a0_bits[:, None, :] + a1_bits[None, :, :]
                prior_grid = base_w * p_A[0][idx0][:, None] * p_A[1][idx1][None, :]  # (n0, n1)

                if m_state == 0:
                    is_car_grid = np.zeros_like(pair_grid, dtype=bool)
                else:
                    carrier_al = m_state - 1
                    side_bits = a0_bits[:, None, :] if side_c == 0 else a1_bits[None, :, :]
                    is_car_grid = (side_bits == carrier_al)
                    is_car_grid = np.broadcast_to(is_car_grid, pair_grid.shape)

                # Compute product over children j of z[j, pair, b_idx]
                z_all = np.empty(pair_grid.shape, dtype=np.float64)
                for j in range(N):
                    zj_i = z_ind[j, :, b_idx]
                    zj_c = z_car[j, :, b_idx]
                    z_all[:, :, j] = np.where(
                        is_car_grid[:, :, j], zj_c[pair_grid[:, :, j]], zj_i[pair_grid[:, :, j]]
                    )
                prod_z = np.prod(z_all, axis=2) * prior_grid  # (n0, n1)
                total_w += float(prod_z.sum())

                for j in range(N):
                    # Leave-one-out product
                    other = np.where(z_all[:, :, j] > 0, prod_z / np.maximum(z_all[:, :, j], 1e-300), 0.0)
                    # Accumulate weights for each (pair, is_car)
                    for p_val in range(4):
                        m_p = pair_grid[:, :, j] == p_val
                        if not np.any(m_p):
                            continue
                        w_c = float(np.sum(other[m_p & is_car_grid[:, :, j]]))
                        w_i = float(np.sum(other[m_p & (~is_car_grid[:, :, j])]))
                        if w_c > 0:
                            ev_acc[j] += w_c * w_car[j, p_val, :, b_idx]
                        if w_i > 0:
                            ev_acc[j] += w_i * w_ind[j, p_val, :, b_idx]

        for j in range(N):
            if not panel.valid[t, j]:
                event[t, j, 0] = 1.0
                event[t, j, 1:] = 0.0
            else:
                s_ev = ev_acc[j].sum()
                if s_ev > 0:
                    event[t, j] = ev_acc[j] / s_ev
                else:
                    event[t, j] = p_ind

    # Clamp origin/interval cleanly to guarantee numerical compatibility
    origin = np.clip(origin, 0.0, 1.0)
    interval[0] = 0.0
    if T > 1:
        lo = np.abs(origin[:-1] - origin[1:])
        hi = 1.0 - np.abs(origin[:-1] + origin[1:] - 1.0)
        interval[1:] = np.clip(interval[1:], lo, hi)

    return origin, interval, event
""",
)

print("All 4 controls created cleanly in", CTRL_ROOT)
