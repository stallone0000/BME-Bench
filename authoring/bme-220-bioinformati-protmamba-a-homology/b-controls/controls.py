#!/usr/bin/env python3
"""Shared clean pack helper and Wrong Controls 3, 4, 5 (naive, decoupled, strong-competent-baseline)."""
import math
import numpy as np


def clean_pack_impl(rows, spans):
    from core.utils import tokenizer
    from core.fim import SpanBatch

    tok_tensor = tokenizer(rows, concatenate=False)
    flat_parts = []
    tuples = []
    windows = {}
    cur = 0
    for r_toks, r_spans in zip(tok_tensor, spans):
        arr = r_toks.detach().cpu().numpy().astype(np.int64, copy=False)
        r_start = cur
        r_end = cur + int(arr.shape[0])
        flat_parts.append(arr)
        tuples.append((r_start, r_end))
        windows[r_start] = [(r_start + 1 + int(a), r_start + 1 + int(b)) for a, b in r_spans]
        cur = r_end
    flat = np.concatenate(flat_parts) if flat_parts else np.empty(0, dtype=np.int64)
    batch = SpanBatch(add_position_ids=True)
    batch.windows = windows
    out_ids, out_pos = batch.apply(flat, tuples)
    return (
        np.ascontiguousarray(out_ids, dtype=np.int64),
        np.ascontiguousarray(out_pos, dtype=np.int64),
    )


def _encode_archive(N, P, ref):
    num_tiles = (N + 31) // 32
    buf = bytearray(num_tiles * 12 * 19)
    for tile in range(num_tiles):
        t0 = tile * 32
        t1 = min(N, t0 + 32)
        for lane in range(12):
            base = (tile * 12 + lane) * 19
            for m in range(16):
                te = t0 + 2 * m
                to = te + 1
                ve = int(P[te, lane]) & 0x0F if te < N else 0
                vo = int(P[to, lane]) & 0x0F if to < N else 0
                buf[base + m] = ve | (vo << 4)
            offs = [t - t0 for t in range(t0, t1) if ref[t, lane]]
            k = len(offs)
            assert k <= 4
            w = k
            for j, off in enumerate(offs):
                w |= (off & 0x1F) << (3 + 5 * j)
            buf[base + 16] = w & 0xFF
            buf[base + 17] = (w >> 8) & 0xFF
            buf[base + 18] = (w >> 16) & 0xFF
    return bytes(buf)


def _extract_schedule(ids):
    N = len(ids)
    starts = np.flatnonzero(ids == 0)
    chain_ends = set()
    chain_ranges = []
    for i in range(len(starts)):
        s = int(starts[i])
        e = int(starts[i + 1]) if i + 1 < len(starts) else N
        chain_ranges.append((s, e))
        chain_ends.add(e - 1)
    num_tiles = (N + 31) // 32
    tile_ends = {min(N, 32 * (tile + 1)) - 1 for tile in range(num_tiles)}
    K = sorted(chain_ends | tile_ends)
    is_K = np.zeros(N, dtype=bool)
    is_K[K] = True
    toggles_before = np.zeros(N, dtype=np.int64)
    if N > 1:
        toggles_before[1:] = np.cumsum(is_K[:-1])
    is_M = np.zeros(N, dtype=bool)
    in_app = False
    for t in range(N):
        tok = int(ids[t])
        if tok == 0:
            in_app = False
        elif tok == 2:
            in_app = True
        elif in_app and 4 <= tok <= 28:
            is_M[t - 1] = True
    use_Q = is_M | ((toggles_before & 1) == 1)
    h = np.zeros(N, dtype=np.float64)
    for s, e in chain_ranges:
        h[e - 1] += 4.0
        for u in range(max(s, e - 4), e - 1):
            h[u] += 1.0
    h[K] += 0.5
    return is_K, is_M, use_Q, h


def compress_naive(ids, positions, key):
    """Wrong Control 3: Nearest-integer rounding, zero refinements, no noise shaping."""
    from core.modules import calibrate
    cal = calibrate(ids, positions, key)
    X = cal[:, :, 0]
    N = len(ids)
    lo = np.floor(X).astype(np.int64)
    hi = np.ceil(X).astype(np.int64)
    P = np.clip(np.rint(X).astype(np.int64), lo, hi)
    ref = np.zeros((N, 12), dtype=np.int64)
    return _encode_archive(N, P, ref)


def compress_decoupled(ids, positions, key):
    """Wrong Control 4: Per-lane decoupled noise shaping (ignores Z pair coupling & delayed clocks)."""
    from core.modules import calibrate
    cal = calibrate(ids, positions, key)
    X = cal[:, :, 0]
    A = cal[:, :, 1:4]
    B = cal[:, :, 4:7]
    N = len(ids)
    is_K, is_M, use_Q, h = _extract_schedule(ids)

    P = np.zeros((N, 12), dtype=np.int64)
    ref = np.zeros((N, 12), dtype=np.int64)
    u = np.zeros((12, 3), dtype=np.float64)
    v = np.zeros((12, 3), dtype=np.float64)
    w = np.zeros((12, 3), dtype=np.float64)
    tile_ref_cnt = np.zeros(12, dtype=np.int64)
    pair_hist = np.zeros((N, 6), dtype=np.int64)

    for t in range(N):
        if t % 32 == 0:
            tile_ref_cnt[:] = 0
        win_lo = max(0, t - 7)
        for l in range(12):
            p = l // 2
            x = X[t, l]
            fl = math.floor(x)
            cl = math.ceil(x)
            if fl == cl:
                cands = [(fl, 0)]
            else:
                cands = [(fl, 0), (cl, 0)]
                used_win = int(np.sum(pair_hist[win_lo:t, p])) + int(pair_hist[t, p])
                if tile_ref_cnt[l] < 4 and used_win < 2 and is_M[t]:
                    cands.append((fl, 1))
            best_cost = 1e30
            best_choice = cands[0]
            best_states = None
            At = A[t, l]
            Bt = B[t, l]
            for p_val, r_val in cands:
                q_val = p_val + 0.5 * r_val
                l_val = q_val if use_Q[t] else float(p_val)
                un = At * u[l] + Bt * (p_val - x)
                vn = At * v[l] + Bt * (q_val - x)
                wn = At * w[l] + Bt * (l_val - x)
                cost = float(np.sum(un * un + vn * vn + wn * wn))
                if is_K[t]:
                    cost += 20.0 * float(np.sum((un - wn) ** 2 + (vn - wn) ** 2))
                if cost < best_cost:
                    best_cost = cost
                    best_choice = (p_val, r_val)
                    best_states = (un, vn, wn)
            P[t, l], ref[t, l] = best_choice
            if best_choice[1]:
                tile_ref_cnt[l] += 1
                pair_hist[t, p] += 1
            u[l], v[l], w[l] = best_states

    return _encode_archive(N, P, ref)


def compress_strong_competent(ids, positions, key):
    """Wrong Control 5: Strong classical/myopic multi-mechanism baseline.

    Features:
    - Exact joint pair-level (2p, 2p+1) search minimizing coupled Z, Y (at M), U/V/W (with h[t]),
      and Switch divergence (U-W)^2 + (V-W)^2 while strictly enforcing k<=4, rolling 8-token
      pair bandwidth <= 2, and excursion <= 1.56.
    - Explicit 12-lane coordinate-descent projection at every delayed cache snapshot tick
      (t_snap = 11, 19, 27, 35, ...) targeting exact a[t_q] and b[t_q] cancellation using
      offline C[t_q] and B[t_q] coefficients!
    """
    from core.modules import calibrate
    cal = calibrate(ids, positions, key)
    X = cal[:, :, 0]
    A = cal[:, :, 1:4]
    B = cal[:, :, 4:7]
    C = cal[:, :, 7:10]
    N = len(ids)
    is_K, is_M, use_Q, h = _extract_schedule(ids)

    # Map snapshot token t_snap -> (clock_type, query_t, i_idx)
    # Preview clock: t_q = 27 + 16*i, snapshot at t_q - 16 = 11 + 16*i (S = U)
    # Full clock:    t_q = 35 + 16*i, snapshot at t_q - 16 = 19 + 16*i (S = V)
    snap_info = {}
    for clock_kind, f0 in (("prev", 27), ("full", 35)):
        i = 0
        while f0 + 16 * i < N:
            tq = f0 + 16 * i
            ts = tq - 16
            snap_info[ts] = (clock_kind, tq, i)
            i += 1

    P = np.zeros((N, 12), dtype=np.int64)
    ref = np.zeros((N, 12), dtype=np.int64)
    U_all = np.zeros((N, 12, 3), dtype=np.float64)
    V_all = np.zeros((N, 12, 3), dtype=np.float64)
    W_all = np.zeros((N, 12, 3), dtype=np.float64)

    u = np.zeros((12, 3), dtype=np.float64)
    v = np.zeros((12, 3), dtype=np.float64)
    w = np.zeros((12, 3), dtype=np.float64)
    z = np.zeros(6, dtype=np.float64)
    tile_ref_cnt = np.zeros(12, dtype=np.int64)
    pair_hist = np.zeros((N, 6), dtype=np.int64)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    inv_sqrt12 = 1.0 / math.sqrt(12.0)

    for t in range(N):
        if t % 32 == 0:
            tile_ref_cnt[:] = 0
        win_lo = max(0, t - 7)
        hw = 1.0 + 3.0 * h[t]
        sw_w = 25.0 if is_K[t] else 6.0
        m_w = 18.0 if is_M[t] else 0.0
        z_w = 8.0

        # Step 1: Joint pair-level optimal choice for each pair p in 0..5
        pair_cands_list = []
        chosen_idx = [0] * 6
        for p in range(6):
            l0, l1 = 2 * p, 2 * p + 1
            used_win = int(np.sum(pair_hist[win_lo:t, p]))
            rem_win = 2 - used_win

            def lane_opts(l):
                x = X[t, l]
                fl = math.floor(x)
                cl = math.ceil(x)
                if fl == cl:
                    return [(fl, 0)]
                opts = [(fl, 0), (cl, 0)]
                if tile_ref_cnt[l] < 4 and rem_win >= 1:
                    opts.append((fl, 1))
                return opts

            o0 = lane_opts(l0)
            o1 = lane_opts(l1)
            At0, Bt0, Ct0 = A[t, l0], B[t, l0], C[t, l0]
            At1, Bt1, Ct1 = A[t, l1], B[t, l1], C[t, l1]
            x0, x1 = X[t, l0], X[t, l1]

            best_cost = 1e30
            best_c = None
            p_cands = []
            for p0, r0 in o0:
                for p1, r1 in o1:
                    if r0 + r1 > rem_win:
                        continue
                    q0 = p0 + 0.5 * r0
                    q1 = p1 + 0.5 * r1
                    lv0 = q0 if use_Q[t] else float(p0)
                    lv1 = q1 if use_Q[t] else float(p1)
                    u0 = At0 * u[l0] + Bt0 * (p0 - x0)
                    v0 = At0 * v[l0] + Bt0 * (q0 - x0)
                    w0 = At0 * w[l0] + Bt0 * (lv0 - x0)
                    u1 = At1 * u[l1] + Bt1 * (p1 - x1)
                    v1 = At1 * v[l1] + Bt1 * (q1 - x1)
                    w1 = At1 * w[l1] + Bt1 * (lv1 - x1)
                    R0 = float(Ct0[0] * w0[0] + Ct0[1] * w0[1] + Ct0[2] * w0[2])
                    R1 = float(Ct1[0] * w1[0] + Ct1[1] * w1[1] + Ct1[2] * w1[2])
                    zp = 0.985 * z[p] + (R0 + R1) * inv_sqrt2
                    y0 = R0 + 0.65 * zp
                    y1 = R1 + 0.65 * zp

                    m_abs = max(
                        float(np.max(np.abs(u0))), float(np.max(np.abs(v0))), float(np.max(np.abs(w0))),
                        float(np.max(np.abs(u1))), float(np.max(np.abs(v1))), float(np.max(np.abs(w1))),
                        abs(zp),
                    )
                    pen = 1e6 * max(0.0, m_abs - 1.45) ** 2 if m_abs > 1.45 else 0.0
                    if m_abs > 1.55:
                        pen += 1e9 * (m_abs - 1.55)

                    state_sq = float(
                        np.sum(u0 * u0 + v0 * v0 + w0 * w0 + u1 * u1 + v1 * v1 + w1 * w1)
                    )
                    sw_sq = float(
                        np.sum((u0 - w0) ** 2 + (v0 - w0) ** 2 + (u1 - w1) ** 2 + (v1 - w1) ** 2)
                    )
                    # Mild penalty on refinements outside M to protect Switch
                    ref_pen = (0.04 if is_M[t] else 0.25) * (r0 + r1)
                    cost = (
                        hw * state_sq
                        + z_w * (zp * zp)
                        + m_w * (y0 * y0 + y1 * y1)
                        + sw_w * sw_sq
                        + ref_pen
                        + pen
                    )
                    cand_rec = (p0, r0, p1, r1, u0, v0, w0, u1, v1, w1, zp, cost, m_abs)
                    idx = len(p_cands)
                    p_cands.append(cand_rec)
                    if cost < best_cost:
                        best_cost = cost
                        best_c = idx
            pair_cands_list.append(p_cands)
            chosen_idx[p] = best_c

        # Step 2: If t is a delayed-cache snapshot tick, run 12-lane (6-pair) coordinate descent
        # to minimize exact delayed clock query E[tq] = 0.5*(a^2 + b^2) alongside base cost!
        if t in snap_info:
            clock_kind, tq, i_idx = snap_info[t]
            Cq = C[tq]
            Bq = B[tq]
            W_old = W_all[tq - 48] if i_idx >= 2 else np.zeros((12, 3), dtype=np.float64)

            def pair_ab(p, c):
                l0, l1 = 2 * p, 2 * p + 1
                s0 = c[4] if clock_kind == "prev" else c[5]
                s1 = c[7] if clock_kind == "prev" else c[8]
                w0, w1 = c[6], c[9]
                a_p = float(np.sum(Cq[l0] * s0) + np.sum(Cq[l1] * s1)) * inv_sqrt12
                if i_idx >= 2:
                    b_p = float(np.sum(Bq[l0] * (w0 - 0.4 * W_old[l0])) + np.sum(Bq[l1] * (w1 - 0.4 * W_old[l1]))) * inv_sqrt12
                else:
                    b_p = float(np.sum(Bq[l0] * w0) + np.sum(Bq[l1] * w1)) * inv_sqrt12
                return a_p, b_p

            # Precompute a_p, b_p for all candidates of each pair
            ab_table = [[pair_ab(p, c) for c in pair_cands_list[p]] for p in range(6)]
            tot_a = sum(ab_table[p][chosen_idx[p]][0] for p in range(6))
            tot_b = sum(ab_table[p][chosen_idx[p]][1] for p in range(6))

            # 3 sweeps of pair coordinate descent + 2-pair simultaneous swap search
            clk_w = 5000.0
            for _sweep in range(3):
                improved = False
                for p in range(6):
                    cur_i = chosen_idx[p]
                    cur_a, cur_b = ab_table[p][cur_i]
                    rem_a = tot_a - cur_a
                    rem_b = tot_b - cur_b
                    best_i = cur_i
                    best_obj = pair_cands_list[p][cur_i][11] + clk_w * 0.5 * (tot_a * tot_a + tot_b * tot_b)
                    for idx, c in enumerate(pair_cands_list[p]):
                        if c[12] > 1.54:
                            continue
                        na = rem_a + ab_table[p][idx][0]
                        nb = rem_b + ab_table[p][idx][1]
                        obj = c[11] + clk_w * 0.5 * (na * na + nb * nb)
                        if obj < best_obj - 1e-12:
                            best_obj = obj
                            best_i = idx
                    if best_i != cur_i:
                        tot_a = rem_a + ab_table[p][best_i][0]
                        tot_b = rem_b + ab_table[p][best_i][1]
                        chosen_idx[p] = best_i
                        improved = True
                if not improved:
                    break

        # Commit chosen pair decisions
        for p in range(6):
            c = pair_cands_list[p][chosen_idx[p]]
            l0, l1 = 2 * p, 2 * p + 1
            P[t, l0], ref[t, l0] = c[0], c[1]
            P[t, l1], ref[t, l1] = c[2], c[3]
            if c[1]:
                tile_ref_cnt[l0] += 1
            if c[3]:
                tile_ref_cnt[l1] += 1
            pair_hist[t, p] = c[1] + c[3]
            u[l0], v[l0], w[l0] = c[4], c[5], c[6]
            u[l1], v[l1], w[l1] = c[7], c[8], c[9]
            z[p] = c[10]
        U_all[t] = u
        V_all[t] = v
        W_all[t] = w

    return _encode_archive(N, P, ref)
