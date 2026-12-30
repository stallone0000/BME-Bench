"""Independent float32 atlas calibration and float64 exact posterior reference solver."""
import numpy as np
import torch as th
from scipy.special import gammaln

B_BITS = np.array([[(b >> 2) & 1, (b >> 1) & 1, b & 1] for b in range(8)], dtype=np.int64)
B_SUM = B_BITS.sum(axis=1)


def ref_atlas(model, clock, start_np, finish_np):
    """Independent float32 calibration strictly following CONTRACT.md."""
    with th.no_grad():
        start = th.from_numpy(np.asarray(start_np, dtype=np.float32)).flatten(0, 1)
        finish = th.from_numpy(np.asarray(finish_np, dtype=np.float32)).flatten(0, 1)
        z0 = model.encoder(start)
        z1 = model.encoder(finish)
        alpha = th.linspace(0.0, 1.0, 11, dtype=th.float32)[None, :, None]
        codes = z0[:, None, :] * (1.0 - alpha) + z1[:, None, :] * alpha
        B = start.shape[0]
        scaled_model = lambda x, t, **kw: model(x, t * 40, **kw)
        x = start.clone()
        for j in range(12):
            tj = th.full((B,), j, dtype=th.int64)
            x = clock.ddim_reverse_sample(
                scaled_model, x, tj, clip_denoised=False, model_kwargs={"z_mod": codes[:, 0]}
            )["sample"]
        xb = x[:, None, :].expand(B, 11, 24).reshape(B * 11, 24).clone()
        cb = codes.reshape(B * 11, 60)
        for j in range(12, -1, -1):
            tj = th.full((B * 11,), j, dtype=th.int64)
            xb = clock.ddim_sample(
                scaled_model, xb, tj, clip_denoised=False, model_kwargs={"z_mod": cb}, eta=0.0
            )["sample"]
        out = xb.reshape(start_np.shape[0], 3, 11, 24).cpu().numpy().astype(np.float64)
    return out


def _compute_inv_Z(step, accept, Q):
    T, R, _, _ = accept.shape
    step_v = step.reshape(T, 3, 22, 11, 2).sum(axis=3)
    inv_Z = np.zeros((T, R, 3, 22, 22, 22), dtype=np.float64)
    for t in range(T):
        sv0, sv1, sv2 = step_v[t, 0], step_v[t, 1], step_v[t, 2]
        acc = accept[t].copy()
        for b in range(8):
            db = int(B_SUM[b])
            for r in range(R):
                if r + db > Q:
                    acc[r, :, b] = 0.0
        acc3 = acc.reshape(R, 3, 2, 2, 2)
        Z = np.einsum("rmijk,ai,bj,ck->rmabc", acc3, sv0, sv1, sv2, optimize=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_Z[t] = np.where(Z > 0.0, 1.0 / Z, 0.0)
    return inv_Z


def _forward_step(alpha_prev, inv_Z_t, step_t, W_t, Ly_t, Q, meter_val):
    R = alpha_prev.shape[0]
    r_idx = np.flatnonzero(alpha_prev.reshape(R, -1).max(axis=1) > 0.0)
    if len(r_idx) == 0:
        return np.zeros_like(alpha_prev), -np.inf
    A = alpha_prev[r_idx] * inv_Z_t[r_idx]
    Ra = len(r_idx)
    A_next = np.zeros((R, 3, 8, 1331), dtype=np.float64)
    s0, s1, s2 = step_t[0], step_t[1], step_t[2]
    for m in range(3):
        for h in range(2):
            if m == 0:
                sub = A[:, 0, h::2, :, :]
                tmp = np.matmul(sub, s2)
                tmp = np.einsum("raib,ic->racb", tmp, s1)
                tmp = np.tensordot(tmp, s0[h::2], axes=([1], [0])).transpose(0, 3, 1, 2)
            elif m == 1:
                sub = A[:, 1, :, h::2, :]
                tmp = np.matmul(sub, s2)
                tmp = np.einsum("rjbk,ji->ribk", tmp, s0)
                tmp = np.tensordot(tmp, s1[h::2], axes=([2], [0])).transpose(0, 1, 3, 2)
            else:
                sub = A[:, 2, :, :, h::2]
                tmp = np.einsum("rijk,jl->rilk", sub, s1)
                tmp = np.einsum("rijk,il->rljk", tmp, s0)
                tmp = np.matmul(tmp, s2[h::2])
            tmp = tmp.reshape(Ra, 11, 2, 11, 2, 11, 2).transpose(0, 2, 4, 6, 1, 3, 5).reshape(Ra, 8, 1331)
            w_mh = W_t[r_idx, m, :, h, :]
            for b in range(8):
                db = int(B_SUM[b])
                for ir, r in enumerate(r_idx):
                    rn = int(r) + db
                    if rn > Q:
                        continue
                    if meter_val >= 0 and rn != meter_val:
                        continue
                    w_j = w_mh[ir, :, b]
                    if w_j.any():
                        A_next[rn, :, b, :] += w_j[:, None] * tmp[ir, b, :][None, :]
    A_next *= Ly_t.reshape(3, 1331)[None, :, None, :]
    A_out = A_next.reshape(R, 3, 2, 2, 2, 11, 11, 11).transpose(0, 1, 5, 2, 6, 3, 7, 4).reshape(R, 3, 22, 22, 22)
    scale = float(A_out.sum())
    if scale <= 0.0:
        return np.zeros_like(A_out), -np.inf
    return A_out / scale, float(np.log(scale))


def _backward_step(beta_next, inv_Z_t, step_t, W_t, Ly_t, Q, meter_val):
    R = beta_next.shape[0]
    G = beta_next.reshape(R, 3, 11, 2, 11, 2, 11, 2).transpose(0, 1, 3, 5, 7, 2, 4, 6).reshape(R, 3, 8, 1331)
    G = G * Ly_t.reshape(3, 1331)[None, :, None, :]
    beta_prev = np.zeros((R, 3, 22, 22, 22), dtype=np.float64)
    s0T, s1T, s2T = step_t[0].T, step_t[1].T, step_t[2].T
    for m in range(3):
        for h in range(2):
            U = np.zeros((R, 8, 1331), dtype=np.float64)
            active_r = []
            for r in range(R):
                any_b = False
                for b in range(8):
                    rn = r + int(B_SUM[b])
                    if rn > Q:
                        continue
                    if meter_val >= 0 and rn != meter_val:
                        continue
                    w_j = W_t[r, m, :, h, b]
                    if w_j.any():
                        U[r, b, :] = w_j @ G[rn, :, b, :]
                        any_b = True
                if any_b:
                    active_r.append(r)
            if not active_r:
                continue
            r_idx = np.array(active_r, dtype=np.int64)
            Ra = len(r_idx)
            U_sub = U[r_idx].reshape(Ra, 2, 2, 2, 11, 11, 11).transpose(0, 4, 1, 5, 2, 6, 3).reshape(Ra, 22, 22, 22)
            if m == 0:
                tmp = np.tensordot(U_sub, s0T[:, h::2], axes=([1], [0])).transpose(0, 3, 1, 2)
                tmp = np.matmul(tmp, s2T)
                tmp = np.einsum("raib,ic->racb", tmp, s1T)
                beta_prev[r_idx, 0, h::2, :, :] = tmp
            elif m == 1:
                tmp = np.tensordot(U_sub, s1T[:, h::2], axes=([2], [0])).transpose(0, 1, 3, 2)
                tmp = np.matmul(tmp, s2T)
                tmp = np.einsum("rjbk,ji->ribk", tmp, s0T)
                beta_prev[r_idx, 1, :, h::2, :] = tmp
            else:
                tmp = np.matmul(U_sub, s2T[:, h::2])
                tmp = np.einsum("rijk,jl->rilk", tmp, s1T)
                tmp = np.einsum("rijk,il->rljk", tmp, s0T)
                beta_prev[r_idx, 2, :, :, h::2] = tmp
    beta_prev *= inv_Z_t
    scale = float(beta_prev.max())
    if scale > 0.0:
        beta_prev /= scale
    return beta_prev


def permanent_marginals_log(log_M, valid_mask):
    """Exact log-space permanent edge marginals for N <= 12 sparse matrices."""
    N = log_M.shape[0]
    row_cols = [np.flatnonzero(valid_mask[n]) for n in range(N)]
    dp_fwd = [dict() for _ in range(N + 1)]
    dp_fwd[0][0] = 0.0
    for n in range(N):
        cur = dp_fwd[n]
        nxt = dp_fwd[n + 1]
        cols = row_cols[n]
        for mask, lval in cur.items():
            for q in cols:
                bit = 1 << int(q)
                if not (mask & bit):
                    nmask = mask | bit
                    cand = lval + float(log_M[n, q])
                    if nmask in nxt:
                        nxt[nmask] = float(np.logaddexp(nxt[nmask], cand))
                    else:
                        nxt[nmask] = cand
    full = (1 << N) - 1
    log_total = dp_fwd[N].get(full, -np.inf)
    if not np.isfinite(log_total):
        raise RuntimeError("No valid bijection with positive joint probability")
    dp_bwd = [dict() for _ in range(N + 1)]
    dp_bwd[N][0] = 0.0
    for n in range(N - 1, -1, -1):
        cur = dp_bwd[n + 1]
        prv = dp_bwd[n]
        cols = row_cols[n]
        for mask, lval in cur.items():
            for q in cols:
                bit = 1 << int(q)
                if not (mask & bit):
                    nmask = mask | bit
                    cand = lval + float(log_M[n, q])
                    if nmask in prv:
                        prv[nmask] = float(np.logaddexp(prv[nmask], cand))
                    else:
                        prv[nmask] = cand
    log_W = np.full((N, N), -np.inf, dtype=np.float64)
    for n in range(N):
        cols = row_cols[n]
        for mask, lf in dp_fwd[n].items():
            rem_base = full ^ mask
            for q in cols:
                bit = 1 << int(q)
                if rem_base & bit:
                    lb = dp_bwd[n + 1].get(rem_base ^ bit, -np.inf)
                    if np.isfinite(lb):
                        cand = lf + float(log_M[n, q]) + lb
                        log_W[n, q] = float(np.logaddexp(log_W[n, q], cand))
    return np.exp(log_W - log_total)


def solve_exact(profiles, batch):
    """Exact float64 conditional posterior marginals (cell, capture) under CONTRACT.md."""
    y = batch["y"]
    N, T, K = y.shape
    accept = batch["accept"]
    R = accept.shape[1]
    Q = R - 1
    prior = batch["prior"]
    initial = batch["initial"]
    step = batch["step"]
    switch = batch["switch"]
    mix = batch["mix"]
    panel = batch["panel"]
    gain = batch["gain"]
    background = batch["background"]
    meter = batch["meter"]
    signal = batch["signal"]
    pulse = batch["pulse"]
    window = batch["window"]
    routing = batch["routing"]

    inv_Z = _compute_inv_Z(step, accept, Q)
    abund = np.expm1(profiles)
    Ly_arr = np.empty((N, T, 3, 11, 11, 11), dtype=np.float64)
    Ly_shift = np.empty((N, T), dtype=np.float64)
    for n in range(N):
        for t in range(T):
            g = panel[t]
            a0 = abund[n, 0, :, :][:, g]
            a1 = abund[n, 1, :, :][:, g]
            a2 = abund[n, 2, :, :][:, g]
            ll = np.empty((3, 11, 11, 11), dtype=np.float64)
            yk = y[n, t].astype(np.float64)
            gk = gain[t]
            bk = background[t]
            for j in range(3):
                m0 = mix[t, j, 0] * a0
                m1 = mix[t, j, 1] * a1
                m2 = mix[t, j, 2] * a2
                mu = bk[None, None, None, :] + gk[None, None, None, :] * (
                    m0[:, None, None, :] + m1[None, :, None, :] + m2[None, None, :, :]
                )
                ll[j] = (yk * np.log(mu) - mu - gammaln(yk + 1.0)).sum(axis=-1)
            mx = float(ll.max())
            Ly_shift[n, t] = mx
            Ly_arr[n, t] = np.exp(ll - mx)

    def make_W(t, p_obs):
        sig = signal[t]
        lp = (
            p_obs[0] * np.log(sig[..., 0]) - sig[..., 0] - gammaln(p_obs[0] + 1.0)
            + p_obs[1] * np.log(sig[..., 1]) - sig[..., 1] - gammaln(p_obs[1] + 1.0)
        )
        mx = float(lp.max())
        W = np.exp(lp - mx)
        W *= accept[t][:, :, None, None, :] * switch[t][None, :, :, None, None]
        return W, mx

    w_idx = np.flatnonzero(window == 1)
    has_handover = len(w_idx) > 0
    t0 = int(w_idx[0]) if has_handover else T
    t1 = int(w_idx[-1]) if has_handover else -1

    cell = np.zeros((N, T, 3, 11, 2), dtype=np.float64)
    capture = np.zeros((N, T, 3), dtype=np.float64)
    log_L_well = np.full((N, N), -np.inf, dtype=np.float64)
    valid_mask = routing > 0.0
    well_cache = []

    for n in range(N):
        alpha0 = np.zeros((R, 3, 22, 22, 22), dtype=np.float64)
        p_init = prior[n, 0][:, None, None] * prior[n, 1][None, :, None] * prior[n, 2][None, None, :]
        alpha0[0] = initial[:, None, None, None] * p_init[None, :, :, :]

        alphas_pre = [None] * t0
        log_pre = 0.0
        cur_a = alpha0
        for t in range(t0):
            W_t, w_sh = make_W(t, pulse[n, t])
            cur_a, sc = _forward_step(cur_a, inv_Z[t], step[t], W_t, Ly_arr[n, t], Q, int(meter[n, t]))
            alphas_pre[t] = cur_a
            log_pre += sc + w_sh + Ly_shift[n, t]
        a_before_ho = cur_a

        betas_post = {}
        cur_b = np.ones((R, 3, 22, 22, 22), dtype=np.float64)
        betas_post[T - 1] = cur_b
        for t in range(T - 1, t1, -1):
            if t == 0:
                break
            W_t, _ = make_W(t, pulse[n, t])
            cur_b = _backward_step(cur_b, inv_Z[t], step[t], W_t, Ly_arr[n, t], Q, int(meter[n, t]))
            betas_post[t - 1] = cur_b

        if not has_handover:
            for t in range(T):
                g = alphas_pre[t] * betas_post[t]
                g /= g.sum()
                capture[n, t] = g.sum(axis=(0, 2, 3, 4))
                cell[n, t, 0] = g.sum(axis=(0, 1, 3, 4)).reshape(11, 2)
                cell[n, t, 1] = g.sum(axis=(0, 1, 2, 4)).reshape(11, 2)
                cell[n, t, 2] = g.sum(axis=(0, 1, 2, 3)).reshape(11, 2)
            well_cache.append(None)
            continue

        q_cols = np.flatnonzero(valid_mask[n])
        q_data = {}
        for q in q_cols:
            a_ho = [None] * (t1 - t0 + 1)
            log_ho = 0.0
            cur = a_before_ho
            W_ho = []
            for t in range(t0, t1 + 1):
                W_t, w_sh = make_W(t, pulse[q, t])
                W_ho.append(W_t)
                cur, sc = _forward_step(cur, inv_Z[t], step[t], W_t, Ly_arr[n, t], Q, int(meter[n, t]))
                a_ho[t - t0] = cur
                log_ho += sc + w_sh + Ly_shift[n, t]
            z_end = float(np.sum(a_ho[-1] * betas_post[t1]))
            if z_end <= 0.0:
                log_L_well[n, q] = -np.inf
                continue
            log_L_well[n, q] = log_pre + log_ho + np.log(z_end)
            b_ho = [None] * (t1 - t0 + 1)
            b_ho[-1] = betas_post[t1]
            cur_b = betas_post[t1]
            for idx in range(t1 - t0, 0, -1):
                t = t0 + idx
                cur_b = _backward_step(cur_b, inv_Z[t], step[t], W_ho[idx], Ly_arr[n, t], Q, int(meter[n, t]))
                b_ho[idx - 1] = cur_b
            b_before_ho = None
            if t0 > 0:
                b_before_ho = _backward_step(b_ho[0], inv_Z[t0], step[t0], W_ho[0], Ly_arr[n, t0], Q, int(meter[n, t0]))
                zb = float(np.sum(a_before_ho * b_before_ho))
                if zb > 0.0:
                    b_before_ho = b_before_ho / zb
            c_ho = np.zeros((t1 - t0 + 1, 3, 11, 2), dtype=np.float64)
            cap_ho = np.zeros((t1 - t0 + 1, 3), dtype=np.float64)
            for idx in range(t1 - t0 + 1):
                g = a_ho[idx] * b_ho[idx]
                g /= g.sum()
                cap_ho[idx] = g.sum(axis=(0, 2, 3, 4))
                c_ho[idx, 0] = g.sum(axis=(0, 1, 3, 4)).reshape(11, 2)
                c_ho[idx, 1] = g.sum(axis=(0, 1, 2, 4)).reshape(11, 2)
                c_ho[idx, 2] = g.sum(axis=(0, 1, 2, 3)).reshape(11, 2)
            q_data[int(q)] = (c_ho, cap_ho, a_ho[-1] / z_end, b_before_ho)
        well_cache.append((alphas_pre, betas_post, q_data))

    if has_handover:
        valid_M = valid_mask & np.isfinite(log_L_well)
        log_M = np.full((N, N), -np.inf, dtype=np.float64)
        log_M[valid_M] = np.log(routing[valid_M]) + log_L_well[valid_M]
        W_assign = permanent_marginals_log(log_M, valid_M)

        for n in range(N):
            alphas_pre, betas_post, q_data = well_cache[n]
            for q, (c_ho, cap_ho, _, _) in q_data.items():
                w = W_assign[n, q]
                if w > 0.0:
                    cell[n, t0 : t1 + 1] += w * c_ho
                    capture[n, t0 : t1 + 1] += w * cap_ho
            if t0 > 0:
                b_mix = np.zeros((R, 3, 22, 22, 22), dtype=np.float64)
                for q, (_, _, _, b_bh) in q_data.items():
                    w = W_assign[n, q]
                    if w > 0.0:
                        b_mix += w * b_bh
                cur_b = b_mix
                for t in range(t0 - 1, -1, -1):
                    g = alphas_pre[t] * cur_b
                    g /= g.sum()
                    capture[n, t] = g.sum(axis=(0, 2, 3, 4))
                    cell[n, t, 0] = g.sum(axis=(0, 1, 3, 4)).reshape(11, 2)
                    cell[n, t, 1] = g.sum(axis=(0, 1, 2, 4)).reshape(11, 2)
                    cell[n, t, 2] = g.sum(axis=(0, 1, 2, 3)).reshape(11, 2)
                    if t > 0:
                        W_t, _ = make_W(t, pulse[n, t])
                        cur_b = _backward_step(cur_b, inv_Z[t], step[t], W_t, Ly_arr[n, t], Q, int(meter[n, t]))
            if t1 < T - 1:
                a_mix = np.zeros((R, 3, 22, 22, 22), dtype=np.float64)
                for q, (_, _, a_end, _) in q_data.items():
                    w = W_assign[n, q]
                    if w > 0.0:
                        a_mix += w * a_end
                cur_a = a_mix
                for t in range(t1 + 1, T):
                    W_t, _ = make_W(t, pulse[n, t])
                    cur_a, _ = _forward_step(cur_a, inv_Z[t], step[t], W_t, Ly_arr[n, t], Q, int(meter[n, t]))
                    g = cur_a * betas_post[t]
                    g /= g.sum()
                    capture[n, t] = g.sum(axis=(0, 2, 3, 4))
                    cell[n, t, 0] = g.sum(axis=(0, 1, 3, 4)).reshape(11, 2)
                    cell[n, t, 1] = g.sum(axis=(0, 1, 2, 4)).reshape(11, 2)
                    cell[n, t, 2] = g.sum(axis=(0, 1, 2, 3)).reshape(11, 2)

    return cell, capture


def compute_scores(X, P_sub, H_sub, P_ref, H_ref):
    """Exact conditional expected losses per CONTRACT.md."""
    q_sub = P_sub.sum(axis=-1)
    q_ref = P_ref.sum(axis=-1)

    mu_hat = np.einsum("ntcp,ncpg->ntcg", q_sub, X)
    diff2 = (mu_hat[:, :, :, None, :] - X[:, None, :, :, :]) ** 2
    expr = float(np.mean((q_ref[:, :, :, :, None] * diff2).sum(axis=3)))

    F_sub = np.cumsum(q_sub, axis=-1)[..., :10]
    F_ref = np.cumsum(q_ref, axis=-1)[..., :10]
    phase = float(np.mean((F_ref * (F_sub - 1.0) ** 2 + (1.0 - F_ref) * (F_sub ** 2)).sum(axis=-1)))

    a_sub = P_sub[..., 1].sum(axis=-1)
    a_ref = P_ref[..., 1].sum(axis=-1)
    act = float(np.mean(a_ref * (1.0 - a_sub) ** 2 + (1.0 - a_ref) * (a_sub ** 2)))

    cap = float(np.mean((H_ref * (H_sub - 1.0) ** 2 + (1.0 - H_ref) * (H_sub ** 2)).sum(axis=-1)))

    state = float(np.mean(-(P_ref * np.log(np.maximum(1e-12, P_sub))).sum(axis=(-2, -1))))

    return {"Expression": expr, "Phase": phase, "Activity": act, "Capture": cap, "State": state}
