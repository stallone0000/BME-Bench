"""Independent exact reference solver for atlas calibration and coupled plate smoothing."""
import numpy as np
from scipy.special import gammaln
import torch

POPCOUNT = np.array([bin(b).count("1") for b in range(8)], dtype=np.int64)


def reference_atlas(model, clock, start_np, finish_np):
    """Exact float32 DDIM round-trip calibration matching CONTRACT.md."""
    n_wells = start_np.shape[0]
    start = torch.from_numpy(np.ascontiguousarray(start_np, dtype=np.float32)).reshape(3 * n_wells, 24)
    finish = torch.from_numpy(np.ascontiguousarray(finish_np, dtype=np.float32)).reshape(3 * n_wells, 24)

    with torch.no_grad():
        z0 = model.encoder(start)
        z1 = model.encoder(finish)
        weights = torch.linspace(0.0, 1.0, 11, dtype=torch.float32)
        codes = z0[:, None, :] * (1.0 - weights[None, :, None]) + z1[:, None, :] * weights[None, :, None]

        def wrapped(x, t, **kw):
            return model(x, t * 40, **kw)

        x = start.clone()
        z_start = codes[:, 0, :]
        for j in range(12):
            t_idx = torch.full((3 * n_wells,), j, dtype=torch.int64)
            x = clock.ddim_reverse_sample(
                wrapped,
                x,
                t_idx,
                clip_denoised=False,
                denoised_fn=None,
                model_kwargs={"z_mod": z_start},
                eta=0.0,
            )["sample"]

        x_all = x[:, None, :].expand(3 * n_wells, 11, 24).reshape(33 * n_wells, 24).clone()
        z_all = codes.reshape(33 * n_wells, 60)
        for j in range(12, -1, -1):
            t_idx = torch.full((33 * n_wells,), j, dtype=torch.int64)
            x_all = clock.ddim_sample(
                wrapped,
                x_all,
                t_idx,
                clip_denoised=False,
                denoised_fn=None,
                cond_fn=None,
                model_kwargs={"z_mod": z_all},
                eta=0.0,
            )["sample"]

        return x_all.reshape(n_wells, 3, 11, 24).cpu().numpy()


def _precompute_visit_factors(batch):
    step = batch["step"]
    flow = batch["flow"]
    order = batch["order"]
    accept = batch["accept"]
    switch = batch["switch"]
    T, R = accept.shape[:2]
    Q = R - 1

    r_grid = np.arange(R)[:, None]
    valid_rb = (r_grid + POPCOUNT[None, :]) <= Q

    visit_data = []
    for t in range(T):
        i, k, l = int(order[t, 0]), int(order[t, 1]), int(order[t, 2])
        inv_ord = [0, 0, 0]
        inv_ord[i] = 0
        inv_ord[k] = 1
        inv_ord[l] = 2

        W_i = step[t, i][None, :, :] * flow[t, i]
        W_k = step[t, k][None, :, :] * flow[t, k]
        W_l = step[t, l][None, :, :] * flow[t, l]

        W_i_pv = W_i.reshape(22, 22, 11, 2)
        W_k_pv = W_k.reshape(22, 22, 11, 2)
        W_l_pv = W_l.reshape(22, 22, 11, 2)

        M_l = W_l_pv.sum(axis=2)
        M_l_pv = M_l.reshape(11, 2, 22, 2)
        M_kl = np.einsum("abpv,pvcd->abcvd", W_k_pv, M_l_pv, optimize=True)
        M_kl_pv = M_kl.reshape(11, 2, 22, 22, 2, 2)
        S_ord = np.einsum("capv,pvbcde->abcvde", W_i_pv, M_kl_pv, optimize=True)
        S_012 = S_ord.transpose(
            inv_ord[0], inv_ord[1], inv_ord[2],
            3 + inv_ord[0], 3 + inv_ord[1], 3 + inv_ord[2],
        ).reshape(22, 22, 22, 8)
        acc_valid = accept[t] * valid_rb[:, None, :]
        Z_t = np.einsum("ijkb,rmb->ijkrm", S_012, acc_valid, optimize=True)

        visit_data.append({
            "ord": (i, k, l),
            "inv_ord": tuple(inv_ord),
            "W_i_mat": np.ascontiguousarray(W_i_pv.transpose(0, 3, 2, 1)),
            "W_k_mat": np.ascontiguousarray(W_k_pv.transpose(0, 3, 2, 1)),
            "W_l_mat": np.ascontiguousarray(W_l_pv.transpose(0, 3, 2, 1)),
            "Z_t": Z_t,
            "acc_valid": acc_valid,
            "switch_t": switch[t],
        })
    return visit_data


def _compute_log_Ly(profiles, batch, n, t):
    panel_t = batch["panel"][t]
    gain_t = batch["gain"][t]
    bg_t = batch["background"][t]
    mix_t = batch["mix"][t]
    y_nt = batch["y"][n, t]

    E = np.expm1(profiles[n, :, :, :][:, :, panel_t])
    c0 = mix_t[:, 0, None, None] * E[0][None, :, :]
    c1 = mix_t[:, 1, None, None] * E[1][None, :, :]
    c2 = mix_t[:, 2, None, None] * E[2][None, :, :]
    mu = bg_t[None, None, None, None, :] + gain_t[None, None, None, None, :] * (
        c0[:, :, None, None, :] + c1[:, None, :, None, :] + c2[:, None, None, :, :]
    )
    log_L = np.sum(y_nt * np.log(mu) - mu - gammaln(y_nt + 1.0), axis=-1)
    shift = float(log_L.max())
    return np.exp(log_L - shift), shift


def _compute_log_Lp(batch, t, row):
    sig = batch["signal"][t]
    obs = batch["pulse"][row, t]
    log_L = np.sum(obs * np.log(sig) - sig - gammaln(obs + 1.0), axis=-1)
    shift = float(log_L.max())
    return np.exp(log_L - shift), shift


def _build_M_blk(vdata, Lp, meter_val, R):
    acc_valid = vdata["acc_valid"]
    sw = vdata["switch_t"]
    K_p = sw[None, :, :, None, None] * acc_valid[:, :, None, None, :] * Lp

    valid_rnext = [int(meter_val)] if meter_val >= 0 else list(range(R))
    n_rn = len(valid_rnext)

    M = np.zeros((2, 2, 2, R, 3, 8, n_rn, 3), dtype=np.float64)
    for b in range(8):
        sa = int(POPCOUNT[b])
        for rn_idx, rn in enumerate(valid_rnext):
            r = rn - sa
            if r < 0:
                continue
            k0 = K_p[r, 0, :, :, b].T
            k1 = K_p[r, 1, :, :, b].T
            k2 = K_p[r, 2, :, :, b].T
            M[:, :, :, r, 0, b, rn_idx, :] = k0[:, None, None, :]
            M[:, :, :, r, 1, b, rn_idx, :] = k1[None, :, None, :]
            M[:, :, :, r, 2, b, rn_idx, :] = k2[None, None, :, :]
    return M.reshape(8, R * 3, 8 * n_rn * 3), valid_rnext


def _forward_step(alpha_prev, vdata, Ly, Lp, meter_val, R):
    Z_t = vdata["Z_t"]
    i, k, l = vdata["ord"]
    inv_ord = vdata["inv_ord"]

    u = alpha_prev / Z_t
    M_blk, valid_rnext = _build_M_blk(vdata, Lp, meter_val, R)
    n_rn = len(valid_rnext)
    C = n_rn * 3

    u_blk = np.ascontiguousarray(
        u.reshape(11, 2, 11, 2, 11, 2, R, 3).transpose(1, 3, 5, 0, 2, 4, 6, 7)
    ).reshape(8, 1331, R * 3)
    A_blk = np.matmul(u_blk, M_blk)
    A = A_blk.reshape(2, 2, 2, 11, 11, 11, 2, 2, 2, C).transpose(
        3, 0, 4, 1, 5, 2, 6, 7, 8, 9
    ).reshape(22, 22, 22, 2, 2, 2, C)

    B = A.transpose(i, k, l, 3 + i, 3 + k, 3 + l, 6)
    B_t = np.ascontiguousarray(B.transpose(2, 3, 0, 1, 4, 5, 6)).reshape(22, 2, 22, 22 * 4 * C)
    B1 = np.matmul(vdata["W_i_mat"], B_t).reshape(22, 2, 11, 22, 2, 2, C)
    B1_t = np.ascontiguousarray(B1.transpose(2, 1, 4, 3, 0, 5, 6)).reshape(22, 2, 22, 22 * 2 * C)
    B2 = np.matmul(vdata["W_k_mat"], B1_t).reshape(22, 2, 11, 22, 2, C)
    B2_t = np.ascontiguousarray(B2.transpose(2, 1, 4, 3, 0, 5)).reshape(22, 2, 22, 22 * C)
    B3 = np.matmul(vdata["W_l_mat"], B2_t).reshape(22, 2, 11, 22, n_rn, 3)

    B3 = B3.transpose(3, 0, 2, 1, 4, 5).reshape(22, 22, 22, n_rn, 3)
    B3 = B3.transpose(inv_ord[0], inv_ord[1], inv_ord[2], 3, 4)

    Ly_t = Ly.transpose(1, 2, 3, 0)
    B3 = (B3.reshape(11, 2, 11, 2, 11, 2, n_rn, 3) * Ly_t[:, None, :, None, :, None, None, :]).reshape(
        22, 22, 22, n_rn, 3
    )

    if meter_val >= 0:
        alpha_next = np.zeros((22, 22, 22, R, 3), dtype=np.float64)
        alpha_next[:, :, :, int(meter_val), :] = B3[:, :, :, 0, :]
    else:
        alpha_next = B3

    scale = float(alpha_next.max())
    if scale > 0.0:
        return alpha_next / scale, np.log(scale)
    return alpha_next, -np.inf


def _backward_step(beta_next, vdata, Ly, Lp, meter_val, R):
    Z_t = vdata["Z_t"]
    i, k, l = vdata["ord"]
    inv_ord = vdata["inv_ord"]

    M_blk, valid_rnext = _build_M_blk(vdata, Lp, meter_val, R)
    n_rn = len(valid_rnext)
    C = n_rn * 3

    G = beta_next[:, :, :, int(meter_val):int(meter_val) + 1, :] if meter_val >= 0 else beta_next
    Ly_t = Ly.transpose(1, 2, 3, 0)
    G = (G.reshape(11, 2, 11, 2, 11, 2, n_rn, 3) * Ly_t[:, None, :, None, :, None, None, :]).reshape(
        22, 22, 22, n_rn, 3
    )
    G = G.transpose(i, k, l, 3, 4).reshape(22, 22, 11, 2, C)

    G_t = np.ascontiguousarray(G.transpose(1, 3, 2, 0, 4)).reshape(22, 2, 11, 22 * C)
    G2 = np.matmul(np.swapaxes(vdata["W_l_mat"], -1, -2), G_t).reshape(11, 2, 2, 22, 22, C)
    G2_t = np.ascontiguousarray(G2.transpose(4, 1, 0, 3, 2, 5)).reshape(22, 2, 11, 22 * 2 * C)
    G1 = np.matmul(np.swapaxes(vdata["W_k_mat"], -1, -2), G2_t).reshape(11, 2, 2, 22, 22, 2, C)
    G1_t = np.ascontiguousarray(G1.transpose(4, 1, 0, 3, 2, 5, 6)).reshape(22, 2, 11, 22 * 4 * C)
    G0 = np.matmul(np.swapaxes(vdata["W_i_mat"], -1, -2), G1_t).reshape(22, 2, 22, 22, 2, 2, C)

    s_axes = [2, 3, 0]
    v_axes = [1, 4, 5]
    G0 = G0.transpose(
        s_axes[inv_ord[0]], s_axes[inv_ord[1]], s_axes[inv_ord[2]],
        v_axes[inv_ord[0]], v_axes[inv_ord[1]], v_axes[inv_ord[2]], 6,
    ).reshape(11, 2, 11, 2, 11, 2, 8 * C)

    G0_blk = np.ascontiguousarray(G0.transpose(1, 3, 5, 0, 2, 4, 6)).reshape(8, 1331, 8 * C)
    u_blk = np.matmul(G0_blk, np.swapaxes(M_blk, -1, -2))
    u_adj = u_blk.reshape(2, 2, 2, 11, 11, 11, R, 3).transpose(
        3, 0, 4, 1, 5, 2, 6, 7
    ).reshape(22, 22, 22, R, 3)

    beta_prev = u_adj / Z_t
    scale = float(beta_prev.max())
    if scale > 0.0:
        return beta_prev / scale, np.log(scale)
    return beta_prev, -np.inf


def _choose_well_order(A_list, B_list):
    N = len(A_list)
    rem = set(range(N))
    used_a = set()
    used_b = set()
    order = []
    while rem:
        best = None
        best_key = None
        for n in sorted(rem):
            sa = set(A_list[n])
            sb = set(B_list[n])
            new_cnt = len(sa - used_a) + len(sb - used_b)
            overlap = len(sa & used_a) + len(sb & used_b)
            key = (new_cnt, -overlap, len(sa) * len(sb), n)
            if best_key is None or key < best_key:
                best_key = key
                best = n
        order.append(best)
        rem.remove(best)
        used_a.update(A_list[best])
        used_b.update(B_list[best])
    return order


def _plate_marginals(log_U, A_list, B_list, B_target, R):
    N = len(A_list)
    full_mask = (1 << N) - 1
    w_order = _choose_well_order(A_list, B_list)

    suf_a = [0] * (N + 1)
    suf_b = [0] * (N + 1)
    for k in range(N - 1, -1, -1):
        w = w_order[k]
        ma = 0
        for a in A_list[w]:
            ma |= (1 << a)
        mb = 0
        for b in B_list[w]:
            mb |= (1 << b)
        suf_a[k] = suf_a[k + 1] | ma
        suf_b[k] = suf_b[k + 1] | mb

    fwd_states = [set() for _ in range(N + 1)]
    fwd_states[0].add(0)
    for k in range(N):
        w = w_order[k]
        sa_next = suf_a[k + 1]
        sb_next = suf_b[k + 1]
        nxt = fwd_states[k + 1]
        for st in fwd_states[k]:
            ma = st >> N
            mb = st & full_mask
            for a in A_list[w]:
                if ma & (1 << a):
                    continue
                nma = ma | (1 << a)
                if (nma | sa_next) != full_mask:
                    continue
                for b in B_list[w]:
                    if mb & (1 << b):
                        continue
                    nmb = mb | (1 << b)
                    if (nmb | sb_next) != full_mask:
                        continue
                    nxt.add((nma << N) | nmb)

    valid_states = [set() for _ in range(N + 1)]
    goal = (full_mask << N) | full_mask
    if goal not in fwd_states[N]:
        raise RuntimeError("No valid bijection pair exists")
    valid_states[N].add(goal)
    for k in range(N - 1, -1, -1):
        w = w_order[k]
        nxt_valid = valid_states[k + 1]
        cur_valid = valid_states[k]
        for st in fwd_states[k]:
            ma = st >> N
            mb = st & full_mask
            ok = False
            for a in A_list[w]:
                if ma & (1 << a):
                    continue
                nma = ma | (1 << a)
                for b in B_list[w]:
                    if mb & (1 << b):
                        continue
                    nmb = mb | (1 << b)
                    if ((nma << N) | nmb) in nxt_valid:
                        ok = True
                        break
                if ok:
                    break
            if ok:
                cur_valid.add(st)

    d_lo = [R] * N
    d_hi = [-1] * N
    ab_shift = np.full((N, N, N), -np.inf, dtype=np.float64)
    U = np.zeros_like(log_U)
    for n in range(N):
        for a in A_list[n]:
            for b in B_list[n]:
                finite_ds = np.flatnonzero(np.isfinite(log_U[n, a, b]))
                if finite_ds.size > 0:
                    d_lo[n] = min(d_lo[n], int(finite_ds[0]))
                    d_hi[n] = max(d_hi[n], int(finite_ds[-1]))
                    mx = float(log_U[n, a, b, finite_ds].max())
                    ab_shift[n, a, b] = mx
                    U[n, a, b, finite_ds] = np.exp(log_U[n, a, b, finite_ds] - mx)

    suf_lo = [0] * (N + 1)
    suf_hi = [0] * (N + 1)
    for k in range(N - 1, -1, -1):
        w = w_order[k]
        suf_lo[k] = suf_lo[k + 1] + d_lo[w]
        suf_hi[k] = suf_hi[k + 1] + d_hi[w]

    L = B_target + 1

    def add_scaled(target_dict, key, vec, shift):
        mx = float(vec.max())
        if mx <= 0.0:
            return
        s_new = shift + np.log(mx)
        v_new = vec / mx
        if key not in target_dict:
            target_dict[key] = [v_new, s_new]
        else:
            v_old, s_old = target_dict[key]
            if s_new > s_old:
                v_comb = v_old * np.exp(s_old - s_new) + v_new
                mx2 = float(v_comb.max())
                target_dict[key] = [v_comb / mx2, s_new + np.log(mx2)]
            else:
                v_comb = v_old + v_new * np.exp(s_new - s_old)
                mx2 = float(v_comb.max())
                target_dict[key] = [v_comb / mx2, s_old + np.log(mx2)]

    fwd = [{} for _ in range(N + 1)]
    init_vec = np.zeros(L, dtype=np.float64)
    init_vec[0] = 1.0
    fwd[0][0] = [init_vec, 0.0]

    for k in range(N):
        w = w_order[k]
        nxt_valid = valid_states[k + 1]
        lo_rem, hi_rem = suf_lo[k + 1], suf_hi[k + 1]
        s_min_nxt = max(0, B_target - hi_rem)
        s_max_nxt = min(B_target, B_target - lo_rem)
        for st, (vec, sh) in fwd[k].items():
            ma = st >> N
            mb = st & full_mask
            for a in A_list[w]:
                if ma & (1 << a):
                    continue
                nma = ma | (1 << a)
                for b in B_list[w]:
                    if mb & (1 << b):
                        continue
                    nmb = mb | (1 << b)
                    nst = (nma << N) | nmb
                    if nst not in nxt_valid:
                        continue
                    sh_ab = ab_shift[w, a, b]
                    if not np.isfinite(sh_ab):
                        continue
                    u_vec = U[w, a, b]
                    out = np.zeros(L, dtype=np.float64)
                    for d in range(R):
                        ud = u_vec[d]
                        if ud <= 0.0:
                            continue
                        lo = max(d, s_min_nxt)
                        if lo <= s_max_nxt:
                            out[lo:s_max_nxt + 1] += vec[lo - d:s_max_nxt + 1 - d] * ud
                    if out.max() > 0.0:
                        add_scaled(fwd[k + 1], nst, out, sh + sh_ab)

    if goal not in fwd[N] or fwd[N][goal][0][B_target] <= 0.0:
        raise RuntimeError("Zero joint plate probability")
    log_Z_plate = fwd[N][goal][1] + np.log(fwd[N][goal][0][B_target])

    bwd = [{} for _ in range(N + 1)]
    end_vec = np.zeros(L, dtype=np.float64)
    end_vec[B_target] = 1.0
    bwd[N][goal] = [end_vec, 0.0]

    gamma = np.zeros_like(log_U)
    for k in range(N - 1, -1, -1):
        w = w_order[k]
        nxt_bwd = bwd[k + 1]
        for st, (f_vec, f_sh) in fwd[k].items():
            ma = st >> N
            mb = st & full_mask
            for a in A_list[w]:
                if ma & (1 << a):
                    continue
                nma = ma | (1 << a)
                for b in B_list[w]:
                    if mb & (1 << b):
                        continue
                    nmb = mb | (1 << b)
                    nst = (nma << N) | nmb
                    if nst not in nxt_bwd:
                        continue
                    b_vec, b_sh = nxt_bwd[nst]
                    sh_ab = ab_shift[w, a, b]
                    if not np.isfinite(sh_ab):
                        continue
                    u_vec = U[w, a, b]
                    log_sf = f_sh + b_sh + sh_ab - log_Z_plate
                    sf = np.exp(log_sf) if log_sf > -740.0 else 0.0
                    out_b = np.zeros(L, dtype=np.float64)
                    for d in range(R):
                        ud = u_vec[d]
                        if ud <= 0.0 or d > B_target:
                            continue
                        if sf > 0.0:
                            dot = float(np.dot(f_vec[:L - d], b_vec[d:]))
                            if dot > 0.0:
                                gamma[w, a, b, d] += sf * ud * dot
                        out_b[:L - d] += b_vec[d:] * ud
                    if out_b.max() > 0.0:
                        add_scaled(bwd[k], st, out_b, b_sh + sh_ab)

    for n in range(N):
        s = float(gamma[n].sum())
        if s <= 0.0:
            raise RuntimeError(f"Zero marginal for well {n}")
        gamma[n] /= s
    return gamma


def reference_resolve(profiles, batch):
    """Exact conditional posterior marginals (cell, capture) in float64."""
    N, T, K = batch["y"].shape
    R = batch["accept"].shape[1]
    C = int(batch["cut"][0])
    B_target = int(batch["balance"][0])
    window = batch["window"]
    meter = batch["meter"]
    routing = batch["routing"]
    reset = batch["reset"]
    seal = batch["seal"]
    prior = batch["prior"]
    initial = batch["initial"]

    visit_data = _precompute_visit_factors(batch)

    Ly = [[None] * T for _ in range(N)]
    Ly_sh = np.zeros((N, T), dtype=np.float64)
    for n in range(N):
        for t in range(T):
            Ly[n][t], Ly_sh[n, t] = _compute_log_Ly(profiles, batch, n, t)

    Lp = [[None] * N for _ in range(T)]
    Lp_sh = np.zeros((T, N), dtype=np.float64)
    for t in range(T):
        for row in range(N):
            Lp[t][row], Lp_sh[t, row] = _compute_log_Lp(batch, t, row)

    A_list = [np.flatnonzero(routing[n] > 0.0).tolist() for n in range(N)]
    B_list = [np.flatnonzero(reset[n] > 0.0).tolist() for n in range(N)]
    has_unc_pre = any(int(window[t]) == 1 for t in range(C + 1))
    has_unc_post = any(int(window[t]) == 1 for t in range(C + 1, T))

    alpha_C = [{} for _ in range(N)]
    alpha_logsh = [{} for _ in range(N)]
    beta_C = [{} for _ in range(N)]
    beta_logsh = [{} for _ in range(N)]

    for n in range(N):
        alpha0 = np.zeros((22, 22, 22, R, 3), dtype=np.float64)
        p012 = prior[n, 0][:, None, None] * prior[n, 1][None, :, None] * prior[n, 2][None, None, :]
        alpha0[:, :, :, 0, :] = p012[:, :, :, None] * initial[None, None, None, :]

        a_keys = A_list[n] if has_unc_pre else [A_list[n][0]]
        for a in a_keys:
            cur = alpha0
            tot_sh = 0.0
            for t in range(C + 1):
                row = a if int(window[t]) == 1 else n
                cur, sh = _forward_step(cur, visit_data[t], Ly[n][t], Lp[t][row], int(meter[n, t]), R)
                tot_sh += sh + Ly_sh[n, t] + Lp_sh[t, row]
            alpha_C[n][a] = cur
            alpha_logsh[n][a] = tot_sh
        if not has_unc_pre:
            for a in A_list[n][1:]:
                alpha_C[n][a] = alpha_C[n][a_keys[0]]
                alpha_logsh[n][a] = alpha_logsh[n][a_keys[0]]

        b_keys = B_list[n] if has_unc_post else [B_list[n][0]]
        for b in b_keys:
            cur = np.ones((22, 22, 22, R, 3), dtype=np.float64)
            tot_sh = 0.0
            for t in range(T - 1, C, -1):
                row = b if int(window[t]) == 1 else n
                cur, sh = _backward_step(cur, visit_data[t], Ly[n][t], Lp[t][row], int(meter[n, t]), R)
                tot_sh += sh + Ly_sh[n, t] + Lp_sh[t, row]
            beta_C[n][b] = cur
            beta_logsh[n][b] = tot_sh
        if not has_unc_post:
            for b in B_list[n][1:]:
                beta_C[n][b] = beta_C[n][b_keys[0]]
                beta_logsh[n][b] = beta_logsh[n][b_keys[0]]

    log_U = np.full((N, N, N, R), -np.inf, dtype=np.float64)
    inner = np.zeros((N, N, N, R), dtype=np.float64)
    for n in range(N):
        for a in A_list[n]:
            ac = alpha_C[n][a]
            sh_a = alpha_logsh[n][a]
            if not np.isfinite(sh_a):
                continue
            for b in B_list[n]:
                bc = beta_C[n][b]
                sh_b = beta_logsh[n][b]
                if not np.isfinite(sh_b):
                    continue
                inn = np.einsum("ijkrm,ijkrm->r", ac, bc)
                inner[n, a, b] = inn
                pos = inn > 0.0
                if np.any(pos):
                    log_U[n, a, b, pos] = (
                        np.log(routing[n, a])
                        + np.log(reset[n, b])
                        + np.log(seal[a, b, pos])
                        + np.log(inn[pos])
                        + sh_a + sh_b
                    )

    gamma = _plate_marginals(log_U, A_list, B_list, B_target, R)

    cell = np.zeros((N, T, 3, 11, 2), dtype=np.float64)
    capture = np.zeros((N, T, 3), dtype=np.float64)

    def accum(n, t, post):
        capture[n, t] += post.sum(axis=(0, 1, 2, 3))
        cell[n, t, 0] += post.sum(axis=(1, 2, 3, 4)).reshape(11, 2)
        cell[n, t, 1] += post.sum(axis=(0, 2, 3, 4)).reshape(11, 2)
        cell[n, t, 2] += post.sum(axis=(0, 1, 3, 4)).reshape(11, 2)

    for n in range(N):
        alpha0 = np.zeros((22, 22, 22, R, 3), dtype=np.float64)
        p012 = prior[n, 0][:, None, None] * prior[n, 1][None, :, None] * prior[n, 2][None, None, :]
        alpha0[:, :, :, 0, :] = p012[:, :, :, None] * initial[None, None, None, :]

        w_abd = np.zeros((N, N, R), dtype=np.float64)
        mask = (gamma[n] > 0.0) & (inner[n] > 0.0)
        w_abd[mask] = gamma[n, mask] / inner[n, mask]

        if has_unc_pre:
            for a in A_list[n]:
                pa = float(gamma[n, a].sum())
                if pa <= 0.0:
                    continue
                # Recompute forward sequence for this single (n, a) -> low peak RSS!
                seq_a = []
                cur_a = alpha0
                for t in range(C + 1):
                    row = a if int(window[t]) == 1 else n
                    cur_a, _ = _forward_step(cur_a, visit_data[t], Ly[n][t], Lp[t][row], int(meter[n, t]), R)
                    seq_a.append(cur_a)
                beta_eff = np.zeros((22, 22, 22, R, 3), dtype=np.float64)
                for b in B_list[n]:
                    wb = w_abd[a, b]
                    if wb.max() > 0.0:
                        beta_eff += beta_C[n][b] * wb[None, None, None, :, None]
                cur_b = beta_eff
                for t in range(C, -1, -1):
                    post = seq_a[t] * cur_b
                    s = float(post.sum())
                    if s > 0.0:
                        post *= (pa / s)
                    accum(n, t, post)
                    if t > 0:
                        row = a if int(window[t]) == 1 else n
                        cur_b, _ = _backward_step(cur_b, visit_data[t], Ly[n][t], Lp[t][row], int(meter[n, t]), R)
        else:
            seq_a = []
            cur_a = alpha0
            for t in range(C + 1):
                cur_a, _ = _forward_step(cur_a, visit_data[t], Ly[n][t], Lp[t][n], int(meter[n, t]), R)
                seq_a.append(cur_a)
            beta_eff = np.zeros((22, 22, 22, R, 3), dtype=np.float64)
            for b in B_list[n]:
                wb = w_abd[:, b, :].sum(axis=0)
                if wb.max() > 0.0:
                    beta_eff += beta_C[n][b] * wb[None, None, None, :, None]
            cur_b = beta_eff
            for t in range(C, -1, -1):
                post = seq_a[t] * cur_b
                s = float(post.sum())
                if s > 0.0:
                    post /= s
                accum(n, t, post)
                if t > 0:
                    cur_b, _ = _backward_step(cur_b, visit_data[t], Ly[n][t], Lp[t][n], int(meter[n, t]), R)

        if C < T - 1:
            if has_unc_post:
                for b in B_list[n]:
                    pb = float(gamma[n, :, b, :].sum())
                    if pb <= 0.0:
                        continue
                    seq_b = {T - 1: np.ones((22, 22, 22, R, 3), dtype=np.float64)}
                    cur_b = seq_b[T - 1]
                    for t in range(T - 1, C + 1, -1):
                        row = b if int(window[t]) == 1 else n
                        cur_b, _ = _backward_step(cur_b, visit_data[t], Ly[n][t], Lp[t][row], int(meter[n, t]), R)
                        seq_b[t - 1] = cur_b
                    alpha_eff = np.zeros((22, 22, 22, R, 3), dtype=np.float64)
                    for a in A_list[n]:
                        wa = w_abd[a, b]
                        if wa.max() > 0.0:
                            alpha_eff += alpha_C[n][a] * wa[None, None, None, :, None]
                    cur_a = alpha_eff
                    for t in range(C + 1, T):
                        row = b if int(window[t]) == 1 else n
                        cur_a, _ = _forward_step(cur_a, visit_data[t], Ly[n][t], Lp[t][row], int(meter[n, t]), R)
                        post = cur_a * seq_b[t]
                        s = float(post.sum())
                        if s > 0.0:
                            post *= (pb / s)
                        accum(n, t, post)
            else:
                seq_b = {T - 1: np.ones((22, 22, 22, R, 3), dtype=np.float64)}
                cur_b = seq_b[T - 1]
                for t in range(T - 1, C + 1, -1):
                    cur_b, _ = _backward_step(cur_b, visit_data[t], Ly[n][t], Lp[t][n], int(meter[n, t]), R)
                    seq_b[t - 1] = cur_b
                alpha_eff = np.zeros((22, 22, 22, R, 3), dtype=np.float64)
                for a in A_list[n]:
                    wa = w_abd[a, :, :].sum(axis=0)
                    if wa.max() > 0.0:
                        alpha_eff += alpha_C[n][a] * wa[None, None, None, :, None]
                cur_a = alpha_eff
                for t in range(C + 1, T):
                    cur_a, _ = _forward_step(cur_a, visit_data[t], Ly[n][t], Lp[t][n], int(meter[n, t]), R)
                    post = cur_a * seq_b[t]
                    s = float(post.sum())
                    if s > 0.0:
                        post /= s
                    accum(n, t, post)

    cell /= cell.sum(axis=(-2, -1), keepdims=True)
    capture /= capture.sum(axis=-1, keepdims=True)
    return cell, capture


def conditional_losses(X, P_ref, H_ref, P_sub, H_sub):
    """Exact conditional expected losses L and optimal Bayes baseline B per CONTRACT.md."""
    q_ref = P_ref.sum(axis=-1)
    q_sub = P_sub.sum(axis=-1)

    X_exp = X[:, None, :, :, :]
    X_bc = np.broadcast_to(X_exp, (*q_sub.shape, 24))
    mu_sub = np.einsum("ntci,ntcig->ntcg", q_sub, X_bc)
    mu_ref = np.einsum("ntci,ntcig->ntcg", q_ref, X_bc)
    diff_sub = (mu_sub[:, :, :, None, :] - X_exp) ** 2
    diff_ref = (mu_ref[:, :, :, None, :] - X_exp) ** 2
    L_expr = float(np.mean(np.sum(q_ref[:, :, :, :, None] * diff_sub, axis=3)))
    B_expr = float(np.mean(np.sum(q_ref[:, :, :, :, None] * diff_ref, axis=3)))

    F_sub = np.cumsum(q_sub, axis=-1)[..., :10]
    F_ref = np.cumsum(q_ref, axis=-1)[..., :10]
    B_phase = float(np.mean(np.sum(F_ref * (1.0 - F_ref), axis=-1)))
    L_phase = float(B_phase + np.mean(np.sum((F_sub - F_ref) ** 2, axis=-1)))

    a_sub = P_sub[..., 1].sum(axis=-1)
    a_ref = P_ref[..., 1].sum(axis=-1)
    B_act = float(np.mean(a_ref * (1.0 - a_ref)))
    L_act = float(B_act + np.mean((a_sub - a_ref) ** 2))

    B_cap = float(np.mean(1.0 - np.sum(H_ref ** 2, axis=-1)))
    L_cap = float(B_cap + np.mean(np.sum((H_sub - H_ref) ** 2, axis=-1)))

    L_state = float(np.mean(-np.sum(P_ref * np.log(np.maximum(1e-12, P_sub)), axis=(-2, -1))))
    B_state = float(np.mean(-np.sum(P_ref * np.log(np.maximum(1e-12, P_ref)), axis=(-2, -1))))

    L = {
        "Expression": L_expr,
        "Phase": L_phase,
        "Activity": L_act,
        "Capture": L_cap,
        "State": L_state,
    }
    B = {
        "Expression": B_expr,
        "Phase": B_phase,
        "Activity": B_act,
        "Capture": B_cap,
        "State": B_state,
    }
    return L, B
