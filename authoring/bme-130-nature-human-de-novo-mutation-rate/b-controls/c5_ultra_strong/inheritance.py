import itertools
import numpy as np

def convert_state(state, haplotype, all_states):
    if haplotype in ["B", "D", "hap2", "hap4"]:
        common_state = set(all_states) ^ set(state)
    else:
        common_state = state
    return common_state


def create_transition_matrix(states, stay_same_likelihood, change_punishment):
    num_states = len(states)
    transition_matrix = np.zeros([num_states, num_states])

    for i in range(num_states):
        for j in range(num_states):

            dissimilarity = len(set(states[i]) ^ set(states[j]))

            if dissimilarity == 0:
                likelihood = stay_same_likelihood
            else:
                likelihood = (stay_same_likelihood - change_punishment) ** dissimilarity

            transition_matrix[i][j] = likelihood

    return transition_matrix


def powerset(iterable):
    "powerset([1,2,3]) --> () (1,) (2,) (3,) (1,2) (1,3) (2,3) (1,2,3)"
    s = list(iterable)
    return itertools.chain.from_iterable(
        itertools.combinations(s, r) for r in range(len(s) + 1)
    )


def marker_table(raw):
    """Encode sibling subsets and canonical A or C carriage."""
    T, N, _ = raw.alt.shape
    children = tuple(range(N))
    states = list(powerset(children))
    bits = np.array([[int(c in s) for c in children] for s in states])
    changes = -np.log2(create_transition_matrix(states, 1., .5)).astype(int)
    calls = raw.alt.copy()
    for t in range(T):
        for side in range(2):
            phase = "ABCD"[2*side + raw.phase[t, side]]
            present = np.flatnonzero(raw.alt[t,:,side] == 1)
            first = convert_state(present, phase, children)
            for c in children:
                if calls[t,c,side] >= 0:
                    calls[t,c,side] = int(c in first)
    return bits, changes, calls


# EDIT BELOW

_STEP_W = np.array([0.06, 0.14, 0.30, 0.30, 0.14, 0.06], dtype=np.float64)


def _find_windows(focus):
    T = len(focus)
    wins = []
    t = 0
    while t < T:
        if focus[t] >= 0:
            c = int(focus[t])
            w0 = t
            while t < T and focus[t] == c:
                t += 1
            wins.append((w0, t - 1, c))
        else:
            t += 1
    return wins


def _solve_side_exact_hf_tract(panel, s, windows, extra_d_em=None):
    """
    Exact per-side HMM over (H_t, F_t, tract_state) using switch, contrast, flip,
    anchor, marker, conversion windows, and exact bridge parity via F-anchor transfer.
    Tract states on side s inside a window:
      0 = not started yet
      1 = just started at t (onset row; MUST continue to t+1)
      2 = active (second or later row of tract; may continue with extend[t+1] or end)
      3 = ended (cannot restart in this window)
      4 = started on OTHER side (so side s cannot start a tract in this window)
    Notice: exact per-side marginalization of conversion tracts! (Paternal/maternal side choice
    is decoupled between the two sides except via prior prob paternal[t0] / 1-paternal[t0].)
    """
    T, N = panel.valid.shape
    K = 1 << N
    bits = panel.bits  # (K, N), 1 = A/C (D=0), 0 = B/D (D=1)
    changes = panel.changes
    X_mat = bits[:, None, :] ^ bits[None, :, :]  # (K, K, N)

    # Map each row to window info: (win_idx, child, is_first, is_last)
    row_win = [None] * T
    for wi, (w0, w1, c) in enumerate(windows):
        for t in range(w0, w1 + 1):
            row_win[t] = (wi, c, t == w0, t == w1)

    # Precompute bit-flip permutation of K states when child c flips donor D
    pow2 = 1 << np.arange(N, dtype=np.int64)
    code_of_k = bits @ pow2  # (K,)
    k_of_code = np.empty(K, dtype=np.int64)
    k_of_code[code_of_k] = np.arange(K, dtype=np.int64)
    flip_child_k = np.empty((N, K), dtype=np.int64)
    for c in range(N):
        flip_child_k[c] = k_of_code[code_of_k ^ (1 << c)]

    # Exact F-only chain with bridges to extract bridge messages at bridge endpoints
    # (exact for F without H, plus we also handle exact bridges inside joint (H,F,tract) if we track F_start!)
    # Even better: track bridge start F bit f_b in {0, 1} during active bridge spans!
    # That makes bridges 100% EXACT inside the joint (H, F, tract) HMM!
    # Check active bridge spans on side s:
    bridge_end_to_start = {}
    bridge_start_to_end = {}
    for t in range(T):
        if panel.bridge[t, s] >= 0:
            i = int(panel.bridge[t, s])
            bridge_end_to_start[t] = (i, int(panel.parity[t, s]))
            bridge_start_to_end[i] = t

    # Is a bridge active carrying F_start across transition (t-1 -> t)?
    # For each row t, active_start[t] is True if some bridge [i, end] has i < t <= end.
    # Actually at row t, we carry f0 in {0,1} if t is strictly inside (i, end] of a bridge;
    # at row i we bind f0 = F_i; at row end we multiply parity(f0 ^ F_end) and marginalize f0.
    in_bridge_span = [False] * T
    for i, end in bridge_start_to_end.items():
        for t in range(i + 1, end + 1):
            in_bridge_span[t] = True

    # Build emissions em[t] of shape (2_f, 2_active_tract, K_h)
    # where active_tract in {0, 1}: 0 means D = H, 1 means D = H ^ e_c on child c
    em = np.ones((T, 2, 2, K), dtype=np.float64)
    for t in range(T):
        # Anchor
        if panel.anchor[t, s] == 0:
            em[t, 0] *= 0.955
            em[t, 1] *= 0.045
        elif panel.anchor[t, s] == 1:
            em[t, 0] *= 0.045
            em[t, 1] *= 0.955

        # Markers on D = H (a=0) and D = H ^ e_c (a=1)
        m_lik_f = np.ones((2, K), dtype=np.float64)
        for j in range(N):
            m = panel.marker[t, j, s]
            if m < 0:
                continue
            e = float(panel.error[t, j, s])
            m_lik_f[0] *= np.where(bits[:, j] == m, 1.0 - e, e)
            m_lik_f[1] *= np.where((1 - bits[:, j]) == m, 1.0 - e, e)

        if extra_d_em is not None:
            # extra_d_em[t, s, j, d_val] for d_val in {0 (A/C), 1 (B/D)}
            for j in range(N):
                ed0 = extra_d_em[t, s, j, 0]
                ed1 = extra_d_em[t, s, j, 1]
                w_k = np.where(bits[:, j] == 1, ed0, ed1)
                m_lik_f[0] *= w_k
                m_lik_f[1] *= w_k

        em[t, :, 0, :] *= m_lik_f
        if row_win[t] is not None:
            c = row_win[t][1]
            em[t, :, 1, :] *= m_lik_f[:, flip_child_k[c]]
        else:
            em[t, :, 1, :] = 0.0

    # Precompute H transition matrices Th[t-1] (K, K)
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

    # Tract state transitions:
    # Outside window: 1 state (z=0, inactive)
    # Inside window: 5 states:
    #   0: not started (inactive)
    #   1: onset on side s (active)
    #   2: continuing on side s (active)
    #   3: ended on side s (inactive)
    #   4: started on other side (inactive)
    # Active indicator for z: 1 iff z in {1, 2}
    def _n_z(t):
        return 5 if row_win[t] is not None else 1

    def _z_active(z):
        return 1 if z in (1, 2) else 0

    def _z_init_at_window_start(t):
        st = float(panel.start[t])
        ps = float(panel.paternal[t]) if s == 0 else (1.0 - float(panel.paternal[t]))
        v = np.zeros(5, dtype=np.float64)
        v[0] = 1.0 - st
        v[1] = st * ps
        v[4] = st * (1.0 - ps)
        return v

    def _z_trans(t):
        # Transition from row t-1 to row t
        w_prev = row_win[t - 1]
        w_curr = row_win[t]
        nz_p = _n_z(t - 1)
        nz_c = _n_z(t)
        Tz = np.zeros((nz_p, nz_c), dtype=np.float64)
        if w_curr is None:
            Tz[:, 0] = 1.0
        elif w_prev is None or w_prev[0] != w_curr[0]:
            # Entering new window at row t
            v = _z_init_at_window_start(t)
            Tz[:, :] = v[None, :]
        else:
            # Continuing inside same window
            st = float(panel.start[t])
            ps = float(panel.paternal[t]) if s == 0 else (1.0 - float(panel.paternal[t]))
            ex = float(panel.extend[t])
            # From 0 (not started): stay 0 (1-st), onset s (st*ps), onset other (st*(1-ps))
            Tz[0, 0] = 1.0 - st
            Tz[0, 1] = st * ps
            Tz[0, 4] = st * (1.0 - ps)
            # From 1 (onset at t-1): MUST continue into t as state 2!
            Tz[1, 2] = 1.0
            # From 2 (active >=2 rows): continue with extend[t], else end (3)
            Tz[2, 2] = ex
            Tz[2, 3] = 1.0 - ex
            # From 3 (ended): stay 3
            Tz[3, 3] = 1.0
            # From 4 (other side): stay 4
            Tz[4, 4] = 1.0
        return Tz

    # State at row t has shape (nb_t, 2_f, nz_t, K) where nb_t = 2 if in_bridge_span[t] else 1
    # Note: if a bridge ends at t AND another starts at t, at row t we resolve the ending bridge
    # parity and collapse f0, then on transition t->t+1 we re-bind new f0 = F_t!
    # Forward pass
    alpha = [None] * T
    # Row 0
    nz0 = _n_z(0)
    a0 = np.zeros((1, 2, nz0, K), dtype=np.float64)
    z0_prior = _z_init_at_window_start(0) if row_win[0] is not None else np.array([1.0])
    f0_prior = np.array([1.0 - panel.flip[0, s], panel.flip[0, s]])
    for f in range(2):
        for z in range(nz0):
            act = _z_active(z)
            a0[0, f, z] = f0_prior[f] * z0_prior[z] * (1.0 / K) * em[0, f, act]
    a0 /= a0.sum()
    alpha[0] = a0

    Tz_list = [_z_trans(t) for t in range(1, T)]

    for t in range(1, T):
        fl = float(panel.flip[t, s])
        Tf = np.array([[1.0 - fl, fl], [fl, 1.0 - fl]])
        Th = Th_list[t - 1]
        Tz = Tz_list[t - 1]

        prev = alpha[t - 1]  # (nb_prev, 2, nz_prev, K)
        # If bridge ended at t-1, its parity was already applied at t-1 and f0 collapsed to nb=1!
        # If a new bridge starts at t-1, expand nb from 1 -> 2 binding f0 = F_{t-1}
        if (t - 1) in bridge_start_to_end:
            # prev has nb=1 (because bridge spans are non-overlapping; any previous bridge ended at <= t-1)
            exp_prev = np.zeros((2, 2, prev.shape[2], K), dtype=np.float64)
            exp_prev[0, 0] = prev[0, 0]
            exp_prev[1, 1] = prev[0, 1]
            prev = exp_prev

        # Propagate H: (..., K) @ Th
        tmp = np.einsum("bfzk,kl->bfzl", prev, Th)
        # Propagate Z:
        tmp = np.einsum("bfzk,zw->bfwk", tmp, Tz)
        # Propagate F:
        tmp = np.einsum("bfzk,fg->bgzk", tmp, Tf)

        # Multiply emissions at row t
        nz_c = _n_z(t)
        em_t = np.empty((2, nz_c, K), dtype=np.float64)
        for z in range(nz_c):
            em_t[:, z, :] = em[t, :, _z_active(z), :]
        tmp *= em_t[None, :, :, :]

        # If a bridge ends at t, multiply parity factor and collapse f0!
        if t in bridge_end_to_start:
            _, par = bridge_end_to_start[t]
            p_mat = (
                np.array([[0.988, 0.012], [0.012, 0.988]])
                if par == 0
                else np.array([[0.012, 0.988], [0.988, 0.012]])
            )
            # tmp is (2_f0, 2_ft, nz, K)
            tmp = np.einsum("bfzk,bf->fzk", tmp, p_mat)[None, :, :, :]

        s_tot = tmp.sum()
        if s_tot > 0:
            tmp /= s_tot
        alpha[t] = tmp

    # Backward pass matching exact forward structure
    beta = [None] * T
    beta[T - 1] = np.ones_like(alpha[T - 1])
    for t in range(T - 2, -1, -1):
        fl = float(panel.flip[t + 1, s])
        Tf = np.array([[1.0 - fl, fl], [fl, 1.0 - fl]])
        Th = Th_list[t]
        Tz = Tz_list[t]

        nxt = beta[t + 1]  # shape matches alpha[t+1]
        # If bridge ended at t+1, expand nxt from nb=1 to nb=2 multiplying parity
        if (t + 1) in bridge_end_to_start:
            _, par = bridge_end_to_start[t + 1]
            p_mat = (
                np.array([[0.988, 0.012], [0.012, 0.988]])
                if par == 0
                else np.array([[0.012, 0.988], [0.988, 0.012]])
            )
            nxt = p_mat[:, :, None, None] * nxt[0][None, :, :, :]

        nz_n = _n_z(t + 1)
        em_n = np.empty((2, nz_n, K), dtype=np.float64)
        for z in range(nz_n):
            em_n[:, z, :] = em[t + 1, :, _z_active(z), :]
        nxt = nxt * em_n[None, :, :, :]

        # Backward F, Z, H
        tmp = np.einsum("bgwk,fg->bfwk", nxt, Tf)
        tmp = np.einsum("bfwk,zw->bfzk", tmp, Tz)
        tmp = np.einsum("bfzl,kl->bfzk", tmp, Th)

        # If a bridge started at t, select diagonal f0 == F_t to collapse back to nb=1!
        if t in bridge_start_to_end:
            out = np.empty((1, 2, tmp.shape[2], K), dtype=np.float64)
            out[0, 0] = tmp[0, 0]
            out[0, 1] = tmp[1, 1]
            tmp = out

        s_tot = tmp.sum()
        if s_tot > 0:
            tmp /= s_tot
        beta[t] = tmp

    # Compute exact origin[t, j], interval[t, j], and post_df[t, f, k_D] (distribution over (F, D))!
    origin_s = np.zeros((T, N), dtype=np.float64)
    interval_s = np.zeros((T, N), dtype=np.float64)
    post_fd = np.zeros((T, 2, K), dtype=np.float64)

    for t in range(T):
        p = alpha[t] * beta[t]  # (nb, 2, nz, K_h)
        p /= p.sum()
        p_fzk = p.sum(axis=0)  # (2, nz, K_h)
        c_win = row_win[t][1] if row_win[t] is not None else -1
        for z in range(p_fzk.shape[1]):
            if _z_active(z) == 1:
                # D state is flip_child_k[c_win] of H state
                for f in range(2):
                    post_fd[t, f, flip_child_k[c_win]] += p_fzk[f, z, :]
            else:
                post_fd[t] += p_fzk[:, z, :]
        post_d = post_fd[t].sum(axis=0)  # (K,)
        origin_s[t] = post_d @ bits

    # Exact interval change probabilities for D_{t-1} != D_t
    for t in range(1, T):
        fl = float(panel.flip[t, s])
        Tf = np.array([[1.0 - fl, fl], [fl, 1.0 - fl]])
        Th = Th_list[t - 1]
        Tz = Tz_list[t - 1]

        prev = alpha[t - 1]
        if (t - 1) in bridge_start_to_end:
            exp_prev = np.zeros((2, 2, prev.shape[2], K), dtype=np.float64)
            exp_prev[0, 0] = prev[0, 0]
            exp_prev[1, 1] = prev[0, 1]
            prev = exp_prev

        nxt = beta[t]
        if t in bridge_end_to_start:
            _, par = bridge_end_to_start[t]
            p_mat = (
                np.array([[0.988, 0.012], [0.012, 0.988]])
                if par == 0
                else np.array([[0.012, 0.988], [0.988, 0.012]])
            )
            nxt = p_mat[:, :, None, None] * nxt[0][None, :, :, :]

        nz_c = _n_z(t)
        em_c = np.empty((2, nz_c, K), dtype=np.float64)
        for z in range(nz_c):
            em_c[:, z, :] = em[t, :, _z_active(z), :]
        nxt = nxt * em_c[None, :, :, :]

        # Sum over (b, f_prev, f_curr) first -> joint over (z_prev, k_prev, z_curr, k_curr)
        # First combine nxt with Tf on f_prev: (b, f_prev, z_curr, k_curr)
        nxt_f = np.einsum("bgwl,fg->bfwl", nxt, Tf)
        # Now contract (b, f_prev): joint_zk[z_p, k_p, z_c, k_c]
        joint_zk = np.einsum("bfzk,bfwl->zkwl", prev, nxt_f)
        joint_zk *= Tz[:, None, :, None] * Th[None, :, None, :]
        tot = joint_zk.sum()
        if tot <= 0:
            continue
        joint_zk /= tot

        # Marginalize over (z_p, z_c) split by tract flip status on each child
        c_prev = row_win[t - 1][1] if row_win[t - 1] is not None else -1
        c_curr = row_win[t][1] if row_win[t] is not None else -1

        # Sum over (z_p, z_c) for each child:
        # For child j, D changes iff X_H(j) ^ act_prev(j) ^ act_curr(j) == 1
        # Wait: sum joint_zk over (z_p, z_c) grouped by (act_p, act_c) in {0,1}x{0,1} -> super fast!
        nz_p = prev.shape[2]
        w_act = np.zeros((2, 2, K, K), dtype=np.float64)
        for zp in range(nz_p):
            ap = _z_active(zp)
            for zc in range(nz_c):
                ac = _z_active(zc)
                w_act[ap, ac] += joint_zk[zp, :, zc, :]

        for j in range(N):
            # Does child j have tract flip at t-1 or t?
            p_chg = 0.0
            for ap in range(2):
                jp = ap if j == c_prev else 0
                for ac in range(2):
                    jc = ac if j == c_curr else 0
                    flip_d = jp ^ jc
                    w_mat = w_act[ap, ac]
                    if flip_d == 0:
                        p_chg += float(np.sum(w_mat * X_mat[:, :, j]))
                    else:
                        p_chg += float(np.sum(w_mat * (1 - X_mat[:, :, j])))
            interval_s[t, j] = p_chg

    return origin_s, interval_s, post_fd


def _solve_relay_hmm(panel, origin):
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
    windows = _find_windows(panel.focus)

    # Pass 1: exact per-side (H, F, bridge, conversion-tract) HMM on markers + anchors + bridges + contrasts
    origin = np.zeros((T, N, 2), dtype=np.float64)
    interval = np.zeros((T, N, 2), dtype=np.float64)
    post_fd_sides = [None, None]
    for s in range(2):
        o_s, i_s, pfd = _solve_side_exact_hf_tract(panel, s, windows, extra_d_em=None)
        origin[:, :, s] = o_s
        interval[:, :, s] = i_s
        post_fd_sides[s] = pfd

    # Offspring relay HMM + 1 iteration of trace feedback (still NO repeat->inheritance feedback!)
    post_r = _solve_relay_hmm(panel, origin)
    extra_d_em = np.ones((T, 2, N, 2), dtype=np.float64)
    for k in range(2):
        c = int(panel.tracked[k])
        for t in range(T):
            tr = panel.trace[t, k]
            if tr < 0:
                continue
            pr0, pr1 = float(post_r[t, k, 0]), float(post_r[t, k, 1])
            # Side 0 gets trace message weighted by pr0; side 1 weighted by pr1
            # For trace==0: lik(D=0)=0.963, lik(D=1)=0.037; else swapped
            p_m0 = 0.963 if tr == 0 else 0.037
            p_m1 = 0.037 if tr == 0 else 0.963
            extra_d_em[t, 0, c, 0] *= pr0 * p_m0 + pr1 * 0.5
            extra_d_em[t, 0, c, 1] *= pr0 * p_m1 + pr1 * 0.5
            extra_d_em[t, 1, c, 0] *= pr1 * p_m0 + pr0 * 0.5
            extra_d_em[t, 1, c, 1] *= pr1 * p_m1 + pr0 * 0.5

    for s in range(2):
        o_s, i_s, pfd = _solve_side_exact_hf_tract(panel, s, windows, extra_d_em=extra_d_em)
        origin[:, :, s] = o_s
        interval[:, :, s] = i_s
        post_fd_sides[s] = pfd

    post_r = _solve_relay_hmm(panel, origin)

    # Stage 2: exact row-level event inference using Stage-1 post_fd_sides (NO repeat->inheritance feedback)
    ll_child = evidence["ll_child"]
    ll_desc = evidence["ll_desc"]

    L_table = np.zeros((2, K, N), dtype=np.int64)
    L_table[0] = 1 - bits
    L_table[1] = bits
    pow2 = 1 << np.arange(N, dtype=np.int64)
    code_fk = L_table @ pow2
    inv_bits_by_code = np.zeros((K, N), dtype=np.int64)
    for c_code in range(K):
        for j in range(N):
            inv_bits_by_code[c_code, j] = (c_code >> j) & 1

    ll_eff = ll_child.copy()
    for k in range(2):
        c_idx = int(panel.tracked[k])
        pr0 = post_r[:, k, 0][:, None, None]
        pr1 = post_r[:, k, 1][:, None, None]
        l0 = ll_desc[:, k, 0]
        l1 = ll_desc[:, k, 1]
        m_l = np.maximum(l0, l1)
        l_mix = m_l + np.log(np.maximum(pr0 * np.exp(l0 - m_l) + pr1 * np.exp(l1 - m_l), 1e-300))
        ll_eff[:, c_idx] += l_mix[:, :, :, None]

    event = np.zeros((T, N, 13), dtype=np.float64)
    for t in range(T):
        p_L = [np.zeros(K, dtype=np.float64), np.zeros(K, dtype=np.float64)]
        for s in range(2):
            for f in range(2):
                np.add.at(p_L[s], code_fk[f], post_fd_sides[s][t, f])
        p_A = []
        for s in range(2):
            ori = float(panel.orient[t, s])
            p_A.append(ori * p_L[s] + (1.0 - ori) * p_L[s][::-1])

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
        m_weights = [1.0 - mos, mos * al, mos * (1.0 - al)]
        sl = float(panel.slip[t])
        b_weights = [0.5 * sl, 1.0 - sl, 0.5 * sl]

        idx0 = np.flatnonzero(p_A[0] > 1e-6)
        idx1 = np.flatnonzero(p_A[1] > 1e-6)
        ll_t = ll_eff[t]
        shift = np.max(ll_t, axis=(1, 2, 3), keepdims=True)
        lik_t = np.exp(ll_t - shift)
        w_ind = lik_t * p_ind[None, None, :, None]
        w_car = lik_t * p_car[None, None, :, None]
        z_ind = w_ind.sum(axis=2)
        z_car = w_car.sum(axis=2)

        ev_acc = np.zeros((N, 13), dtype=np.float64)
        for b_idx in range(3):
            wb = b_weights[b_idx]
            if wb <= 0.0:
                continue
            for m_state in range(3):
                wm = m_weights[m_state]
                if wm <= 0.0:
                    continue
                base_w = wb * wm
                a0_bits = inv_bits_by_code[idx0]
                a1_bits = inv_bits_by_code[idx1]
                pair_grid = 2 * a0_bits[:, None, :] + a1_bits[None, :, :]
                prior_grid = base_w * p_A[0][idx0][:, None] * p_A[1][idx1][None, :]
                if m_state == 0:
                    is_car_grid = np.zeros_like(pair_grid, dtype=bool)
                else:
                    carrier_al = m_state - 1
                    side_bits = a0_bits[:, None, :] if side_c == 0 else a1_bits[None, :, :]
                    is_car_grid = np.broadcast_to(side_bits == carrier_al, pair_grid.shape)

                z_all = np.empty(pair_grid.shape, dtype=np.float64)
                for j in range(N):
                    zj_i = z_ind[j, :, b_idx]
                    zj_c = z_car[j, :, b_idx]
                    z_all[:, :, j] = np.where(
                        is_car_grid[:, :, j], zj_c[pair_grid[:, :, j]], zj_i[pair_grid[:, :, j]]
                    )
                prod_z = np.prod(z_all, axis=2) * prior_grid
                for j in range(N):
                    other = np.where(z_all[:, :, j] > 0, prod_z / np.maximum(z_all[:, :, j], 1e-300), 0.0)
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
                event[t, j] = (ev_acc[j] / s_ev) if s_ev > 0 else p_ind

    origin = np.clip(origin, 0.0, 1.0)
    interval[0] = 0.0
    if T > 1:
        lo = np.abs(origin[:-1] - origin[1:])
        hi = 1.0 - np.abs(origin[:-1] + origin[1:] - 1.0)
        interval[1:] = np.clip(interval[1:], lo, hi)
    return origin, interval, event
