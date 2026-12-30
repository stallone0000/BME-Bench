def _solve_capped_qp_activeset(G, cap, w_init=None):
    """Exact primal-dual active-set QP on min 0.5 w^T G w s.t. 0 <= w <= cap, sum(w) = 1."""
    k = G.shape[0]
    G_reg = G + 1e-12 * np.eye(k)
    state = np.zeros(k, dtype=np.int8)
    if w_init is not None:
        state[w_init <= 1e-11] = -1
        state[w_init >= cap - 1e-11] = 1
        if not np.any(state == 0):
            state[:] = 0

    w = np.full(k, 1.0 / k, dtype=np.float64)
    for _ in range(28):
        free = np.flatnonzero(state == 0)
        at_cap = np.flatnonzero(state == 1)
        rem_mass = 1.0 - cap * len(at_cap)
        if len(free) == 0:
            g = G_reg @ w
            lam = float(np.median(g))
            v_lo = np.where(state == -1, -(g - lam), -1.0)
            v_hi = np.where(state == 1, g - lam, -1.0)
            if v_lo.max() >= v_hi.max():
                state[int(np.argmax(v_lo))] = 0
            else:
                state[int(np.argmax(v_hi))] = 0
            continue

        m = len(free)
        rhs = (
            -G_reg[np.ix_(free, at_cap)].sum(axis=1) * cap
            if len(at_cap) > 0
            else np.zeros(m, dtype=np.float64)
        )
        K = np.empty((m + 1, m + 1), dtype=np.float64)
        K[:m, :m] = G_reg[np.ix_(free, free)]
        K[:m, m] = 1.0
        K[m, :m] = 1.0
        K[m, m] = 0.0
        b = np.empty(m + 1, dtype=np.float64)
        b[:m] = rhs
        b[m] = rem_mass
        try:
            sol = np.linalg.solve(K, b)
        except np.linalg.LinAlgError:
            K[:m, :m] += 1e-8 * np.eye(m)
            sol = np.linalg.solve(K, b)
        w_f = sol[:m]
        lam = sol[m]

        min_f = float(w_f.min())
        max_f = float(w_f.max())
        if min_f < -1e-11 or max_f > cap + 1e-11:
            if -min_f >= max_f - cap:
                state[free[int(np.argmin(w_f))]] = -1
            else:
                state[free[int(np.argmax(w_f))]] = 1
            continue

        w = np.zeros(k, dtype=np.float64)
        w[free] = np.clip(w_f, 0.0, cap)
        w[at_cap] = cap
        g = G_reg @ w + lam
        bad_lo = np.where(state == -1, -g, -np.inf)
        bad_hi = np.where(state == 1, g, -np.inf)
        m_lo = float(bad_lo.max()) if np.any(state == -1) else -np.inf
        m_hi = float(bad_hi.max()) if np.any(state == 1) else -np.inf
        if max(m_lo, m_hi) <= 1e-10:
            break
        if m_lo >= m_hi:
            state[int(np.argmax(bad_lo))] = 0
        else:
            state[int(np.argmax(bad_hi))] = 0

    w = np.clip(w, 0.0, cap)
    s = float(w.sum())
    if s <= 0.0:
        w = np.full(k, 1.0 / k, dtype=np.float64)
    else:
        w /= s
    return w


def _project_capped_simplex(y, cap):
    lo = float(y.min()) - cap
    hi = float(y.max())
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        if np.clip(y - mid, 0.0, cap).sum() > 1.0:
            lo = mid
        else:
            hi = mid
    w = np.clip(y - 0.5 * (lo + hi), 0.0, cap)
    return w / w.sum()


def reduce_panel(probability, attribution, mass, k, max_weight):
    """Minimax active-set ILS + exact nonlinear polish on the 5-channel capped simplex."""
    n = len(mass)
    k = min(int(k), n)
    cap = float(max_weight)
    if k <= 0:
        return np.zeros(n, dtype=np.float64)
    if k == n:
        return _project_capped_simplex(mass, cap)
    if k == 1:
        info = build_audit_blocks(probability, attribution, mass)
        scores = np.array(
            [eval_5blocks_nonlinear(info, np.eye(1, n, i, dtype=np.float64)[0]).max() for i in range(n)]
        )
        out = np.zeros(n, dtype=np.float64)
        out[int(np.argmin(scores))] = 1.0
        return out

    info = build_audit_blocks(probability, attribution, mass)
    B_lin = info["B_lin"]
    Grams = np.stack([B @ B.T for B in B_lin], axis=0)
    rng = np.random.default_rng(777)

    def optimize_support(G_tot, idx, max_passes=26, top_m=12):
        w = _solve_capped_qp_activeset(G_tot[np.ix_(idx, idx)], cap)
        g_vec = G_tot[:, idx] @ w
        cur = float(w @ g_vec[idx])
        diag = np.diag(G_tot)
        in_set = np.zeros(n, dtype=bool)
        in_set[idx] = True

        for _ in range(max_passes):
            G_col = G_tot[:, idx]
            w_eff = np.maximum(w, 0.03)
            delta = (
                2.0 * w_eff[None, :] * (g_vec[:, None] - g_vec[idx][None, :])
                + (w_eff[None, :] ** 2) * (diag[:, None] + diag[idx][None, :] - 2.0 * G_col)
            )
            dot_mp = g_vec[:, None] - w[None, :] * G_col
            a_opt = np.clip(-dot_mp / np.maximum(diag[:, None], 1e-12), 0.0, cap)
            score_mp = (
                2.0 * a_opt * dot_mp
                + (a_opt ** 2) * diag[:, None]
                - 2.0 * w[None, :] * g_vec[idx][None, :]
                + (w[None, :] ** 2) * diag[idx][None, :]
            )
            score = np.minimum(delta, score_mp)
            score[in_set, :] = np.inf

            m_cand = min(top_m, score.size - 1)
            flat = np.argpartition(score.ravel(), m_cand)[:m_cand]
            flat = flat[np.argsort(score.ravel()[flat], kind="stable")]
            improved = False
            for f in flat:
                j, p = divmod(int(f), k)
                if not np.isfinite(score[j, p]):
                    break
                cand = idx.copy()
                cand[p] = j
                w_c = _solve_capped_qp_activeset(G_tot[np.ix_(cand, cand)], cap, w_init=w)
                val_c = float(w_c @ (G_tot[np.ix_(cand, cand)] @ w_c))
                if val_c < cur - 1e-11:
                    in_set[idx[p]] = False
                    in_set[j] = True
                    idx = cand
                    w = w_c
                    g_vec = G_tot[:, idx] @ w
                    cur = val_c
                    improved = True
                    break
            if not improved:
                break
        return idx, w

    def greedy_init(G_tot):
        diag = np.diag(G_tot)
        idx = [int(np.argmin(diag))]
        w = np.array([1.0], dtype=np.float64)
        for _ in range(1, k):
            g_vec = G_tot[:, idx] @ w
            cur = float(w @ g_vec[idx])
            denom = np.maximum(diag + cur - 2.0 * g_vec, 1e-15)
            a = np.clip((cur - g_vec) / denom, 0.0, 1.0)
            vals = (1.0 - a) ** 2 * cur + 2.0 * a * (1.0 - a) * g_vec + a ** 2 * diag
            vals[idx] = np.inf
            idx.append(int(np.argmin(vals)))
            cap_step = min(1.0, max(cap, 1.0 / len(idx) + 1e-6))
            w = _solve_capped_qp_activeset(G_tot[np.ix_(idx, idx)], cap_step)
        return np.array(idx, dtype=np.int64)

    bw_init = np.array([1.0, 1.0, 1.0, 1.0, 1.8], dtype=np.float64)
    starts = [greedy_init(np.tensordot(bw_init, Grams, axes=(0, 0)))]
    for b in range(5):
        bw0 = np.ones(5, dtype=np.float64)
        bw0[b] = 3.5
        starts.append(greedy_init(np.tensordot(bw0, Grams, axes=(0, 0))))
    for _ in range(12):
        starts.append(rng.choice(n, size=k, replace=False))

    top_supports = []
    best_max = np.inf
    best_idx = starts[0].copy()

    def eval_and_record(idx, w):
        nonlocal best_max, best_idx
        v = np.zeros(n, dtype=np.float64)
        v[idx] = w
        errs = eval_5blocks_nonlinear(info, v)
        mx = float(errs.max())
        top_supports.append((mx, idx.copy(), w.copy()))
        if mx < best_max:
            best_max = mx
            best_idx = idx.copy()
        return errs

    for s_idx in starts:
        idx = s_idx.copy()
        bw = bw_init.copy()
        for outer in range(4):
            G_tot = np.tensordot(bw, Grams, axes=(0, 0))
            idx, w = optimize_support(G_tot, idx, max_passes=24 if outer == 0 else 10, top_m=12)
            errs = eval_and_record(idx, w)
            bw = bw * (np.maximum(errs, 1e-6) / max(float(errs.mean()), 1e-6)) ** 2.0
            bw = 0.08 + 0.92 * bw / bw.mean()

    # Iterated Local Search (ILS) kicks around the elite support.
    avail_all = np.arange(n)
    for pert in range(14):
        idx = best_idx.copy()
        n_kick = min(2 if pert % 2 == 0 else 3, k, n - k)
        if n_kick > 0:
            drop_pos = rng.choice(k, size=n_kick, replace=False)
            mask = np.ones(n, dtype=bool)
            mask[idx] = False
            avail = avail_all[mask]
            idx[drop_pos] = rng.choice(avail, size=n_kick, replace=False)
        bw = np.array([1.0, 1.0, 1.0, 1.0, 1.6]) * rng.uniform(0.7, 1.4, size=5)
        for outer in range(4):
            G_tot = np.tensordot(bw, Grams, axes=(0, 0))
            idx, w = optimize_support(G_tot, idx, max_passes=18, top_m=12)
            errs = eval_and_record(idx, w)
            bw = bw * (np.maximum(errs, 1e-6) / max(float(errs.mean()), 1e-6)) ** 2.2
            bw = 0.06 + 0.94 * bw / bw.mean()

    # Exact-Jacobian nonlinear minimax SLSQP polish on top-5 unique supports.
    top_supports.sort(key=lambda item: item[0])
    seen = set()
    best_v = None
    best_fin = np.inf

    for _, idx, w0 in top_supports:
        key = tuple(sorted(idx.tolist()))
        if key in seen:
            continue
        seen.add(key)
        if len(seen) > 5:
            break

        Qs_s = info["Qs"][idx]
        Rs_s = info["Rs"][idx]
        Ss_s = info["Ss"][idx]
        Cs_s = info["Cs"][idx]
        rs_s = info["rs"][idx]
        Es_s = info["Es"][idx]
        Qs2, Rs2, Ss2, Cs2 = Qs_s * Qs_s, Rs_s * Rs_s, Ss_s * Ss_s, Cs_s * Cs_s
        SC_s = (Ss_s[:, :, None] * Cs_s[:, None, :]).reshape(k, 48)
        rE_s = rs_s[:, None] * Es_s
        t_Q2, t_R2, t_S2, t_C2 = info["t_Q2"], info["t_R2"], info["t_S2"], info["t_C2"]
        t_SC = info["t_SC"].ravel()
        t_rE = info["t_rE"]

        def block_e2_and_grad(w):
            e2 = np.empty(5, dtype=np.float64)
            J = np.empty((5, k), dtype=np.float64)

            def mv_block(Z, Z2, t2, dim):
                m = w @ Z
                v_err = w @ Z2 - m * m - t2
                val = (np.dot(m, m) + np.dot(v_err, v_err)) / dim
                grad = (2.0 / dim) * (Z @ m + Z2 @ v_err - 2.0 * (Z @ (m * v_err)))
                return val, grad

            e2[0], J[0] = mv_block(Qs_s, Qs2, t_Q2, 12.0)
            e2[1], J[1] = mv_block(Rs_s, Rs2, t_R2, 10.0)
            e2[2], J[2] = mv_block(Ss_s, Ss2, t_S2, 12.0)
            e2[3], J[3] = mv_block(Cs_s, Cs2, t_C2, 16.0)

            mS = w @ Ss_s
            mC = w @ Cs_s
            mr = float(w @ rs_s)
            mE = w @ Es_s
            cSC = w @ SC_s - np.outer(mS, mC).ravel() - t_SC
            crE = w @ rE_s - mr * mE - t_rE
            e2[4] = (np.dot(cSC, cSC) + np.dot(crE, crE)) / 62.0
            cSC_mat = cSC.reshape(6, 8)
            g_SC = SC_s @ cSC - Ss_s @ (cSC_mat @ mC) - Cs_s @ (cSC_mat.T @ mS)
            g_rE = rE_s @ crE - rs_s * float(mE @ crE) - Es_s @ (mr * crE)
            J[4] = (2.0 / 62.0) * (g_SC + g_rE)
            return e2, J

        def obj_polish(w):
            e2, J = block_e2_and_grad(w)
            scale = max(float(e2.max()), 1e-12)
            u = e2 / scale
            u7 = u ** 7
            s_u8 = float(np.sum(u * u7))
            val = scale * (s_u8 ** 0.125)
            w_b = (s_u8 ** -0.875) * u7
            return float(val), w_b @ J

        res = minimize(
            obj_polish,
            w0,
            jac=True,
            method="SLSQP",
            bounds=[(0.0, cap)] * k,
            constraints={
                "type": "eq",
                "fun": lambda w: w.sum() - 1.0,
                "jac": lambda w: np.ones(k, dtype=np.float64),
            },
            options={"maxiter": 70, "ftol": 1e-13},
        )
        w_p = _project_capped_simplex(np.clip(res.x, 0.0, cap), cap)
        v_p = np.zeros(n, dtype=np.float64)
        v_p[idx] = w_p
        mx_p = float(eval_5blocks_nonlinear(info, v_p).max())
        if mx_p < best_fin:
            best_fin = mx_p
            best_v = v_p

    return best_v
