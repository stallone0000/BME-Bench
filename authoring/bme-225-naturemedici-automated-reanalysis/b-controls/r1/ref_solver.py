"""Independent exact reference solver built strictly from CONTRACT.md."""
from __future__ import annotations
import math
import numpy as np


def _site_prior_and_read_loglik(case):
    """Return log_w of shape (N, 4, 4) for (site, g, x).
    g = 2*s_M + s_F in 0..3
    x = 2*Z + D in 0..3: 0=(0,0), 1=(0,1), 2=(1,0), 3=(1,1)
    Also returns per-site allowed mask bool (N, 4).
    """
    sites = case['sites']
    n = len(sites)
    w = np.zeros((n, 4, 4), dtype=np.float64)
    for i, s in enumerate(sites):
        dn = float(s['dn'])
        conf = s['confirmed']
        if conf == 'M':
            priors = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        elif conf == 'F':
            priors = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
        else:
            priors = np.array([0.5 * (1.0 - dn), 0.5 * dn, 0.5 * (1.0 - dn), 0.5 * dn], dtype=np.float64)

        b = float(s['bias'])
        e = float(s['error'])
        lb = math.log(b)
        l1b = math.log(1.0 - b)
        le = math.log(e)
        l1e = math.log(1.0 - e)
        (dm, km), (df, kf), (ds, ks) = s['reads']

        ll_m_c = km * lb + (dm - km) * l1b if dm else 0.0
        ll_m_r = km * le + (dm - km) * l1e if dm else 0.0
        ll_f_c = kf * lb + (df - kf) * l1b if df else 0.0
        ll_f_r = kf * le + (df - kf) * l1e if df else 0.0
        ll_s_c = ks * lb + (ds - ks) * l1b if ds else 0.0
        ll_s_r = ks * le + (ds - ks) * l1e if ds else 0.0

        log_mat = np.full((4, 4), -np.inf, dtype=np.float64)
        for g in range(4):
            sm = (g >> 1) & 1
            sf = g & 1
            for x in range(4):
                if priors[x] <= 0.0:
                    continue
                ll = math.log(priors[x])
                ll += ll_m_c if x == 0 else ll_m_r
                ll += ll_f_c if x == 2 else ll_f_r
                s_car = (x == 0 and sm == 1) or (x == 2 and sf == 1)
                ll += ll_s_c if s_car else ll_s_r
                log_mat[g, x] = ll
        m = np.max(log_mat)
        if np.isfinite(m):
            w[i] = np.exp(log_mat - m)
    return w


def brute_force_estimate(case, pairs):
    """Exact brute-force enumeration over all 4 * 4^U states (for U <= 6 unconfirmed sites)."""
    sites = case['sites']
    n = len(sites)
    affected = bool(case['affected'])
    unconf = [i for i, s in enumerate(sites) if s['confirmed'] == '']
    u = len(unconf)
    assert u <= 6, f"Too many unconfirmed sites for brute force: {u}"

    w_site = _site_prior_and_read_loglik(case)

    # Build phase set constraints
    phase_sets = {}
    for i, s in enumerate(sites):
        ph = s['phase']
        if ph is not None:
            phase_sets.setdefault(ph[0], []).append((i, ph[1]))
    phase_list = [members for members in phase_sets.values() if len(members) >= 2]

    # Enumerate all 4^u site assignments for unconfirmed sites
    num_assign = 4 ** u
    # Build (num_assign, n) array of x values
    X = np.zeros((num_assign, n), dtype=np.int8)
    for i, s in enumerate(sites):
        if s['confirmed'] == 'M':
            X[:, i] = 0
        elif s['confirmed'] == 'F':
            X[:, i] = 2
    for bit_idx, site_i in enumerate(unconf):
        div = 4 ** bit_idx
        X[:, site_i] = (np.arange(num_assign) // div) % 4

    Z = X >> 1  # (num_assign, n), 0 or 1

    # Filter by phase sets
    valid = np.ones(num_assign, dtype=bool)
    for members in phase_list:
        i0, side0 = members[0]
        ref_o = Z[:, i0] ^ side0
        for ii, side_i in members[1:]:
            valid &= ((Z[:, ii] ^ side_i) == ref_o)

    X = X[valid]
    Z = Z[valid]
    m_valid = X.shape[0]
    assert m_valid > 0, "No phase-consistent states"

    # Weight array over (4, m_valid)
    weights = np.full((4, m_valid), 0.25, dtype=np.float64)

    # Multiply site priors & reads
    for i in range(n):
        xi = X[:, i]
        for g in range(4):
            weights[g] *= w_site[i, g, xi]
        # Rescale periodically
        mx = np.max(weights)
        if mx > 0:
            weights /= mx

    # Multiply short fragments (depend only on Z, independent of g)
    frag_mult = np.ones(m_valid, dtype=np.float64)
    for junk, calls in case['fragments']:
        junk = float(junk)
        k = len(calls)
        p0 = np.ones(m_valid, dtype=np.float64)
        p1 = np.ones(m_valid, dtype=np.float64)
        for idx, bit, flip in calls:
            flip = float(flip)
            z_col = Z[:, idx]
            a0 = 1 - z_col  # maternal copy
            a1 = z_col      # paternal copy
            p0 *= np.where(a0 == bit, 1.0 - flip, flip)
            p1 *= np.where(a1 == bit, 1.0 - flip, flip)
        frag_mult *= junk * (0.5 ** k) + (1.0 - junk) * 0.5 * (p0 + p1)
        mx = np.max(frag_mult)
        if mx > 0:
            frag_mult /= mx
    weights *= frag_mult[None, :]

    # Multiply molecules
    for sample, junk, calls in case['molecules']:
        junk = float(junk)
        k = len(calls)
        junk_term = junk * (0.5 ** k)
        for g in range(4):
            sm = (g >> 1) & 1
            sf = g & 1
            # Forward HMM for clean molecule: f0, f1 of shape (m_valid,)
            f0 = np.full(m_valid, 0.5, dtype=np.float64)
            f1 = np.full(m_valid, 0.5, dtype=np.float64)
            for c_idx, (idx, bit, flip, sw) in enumerate(calls):
                flip = float(flip)
                sw = float(sw)
                if c_idx > 0:
                    nf0 = f0 * (1.0 - sw) + f1 * sw
                    nf1 = f0 * sw + f1 * (1.0 - sw)
                    f0, f1 = nf0, nf1
                xc = X[:, idx]
                if sample == 'P':
                    a0 = (xc < 2).astype(np.int8)
                    a1 = (xc >= 2).astype(np.int8)
                elif sample == 'M':
                    a0 = (xc == 0).astype(np.int8)
                    a1 = np.zeros(m_valid, dtype=np.int8)
                elif sample == 'F':
                    a0 = (xc == 2).astype(np.int8)
                    a1 = np.zeros(m_valid, dtype=np.int8)
                elif sample == 'S':
                    a0 = ((xc == 0) & (sm == 1)).astype(np.int8)
                    a1 = ((xc == 2) & (sf == 1)).astype(np.int8)
                else:
                    raise ValueError(f"Bad sample {sample}")
                f0 *= np.where(a0 == bit, 1.0 - flip, flip)
                f1 *= np.where(a1 == bit, 1.0 - flip, flip)
            weights[g] *= junk_term + (1.0 - junk) * (f0 + f1)
        mx = np.max(weights)
        if mx > 0:
            weights /= mx

    total = float(np.sum(weights))
    assert total > 0.0, "Zero total probability"
    weights /= total

    w_assign = np.sum(weights, axis=0)  # (m_valid,)
    origin = [float(np.sum(w_assign * Z[:, i])) for i in range(n)]

    scores = []
    w_g3 = weights[3]  # s_M=1, s_F=1
    for i, j in pairs:
        trans = (Z[:, i] != Z[:, j])
        p = float(np.sum(w_assign[trans]))
        both_sib = ((X[:, i] == 0) & (X[:, j] == 2)) | ((X[:, i] == 2) & (X[:, j] == 0))
        p_both = float(np.sum(w_g3[both_sib]))
        q = p_both if affected else (p - p_both)
        scores.append([p, q])
    return origin, scores


def _build_intervals(case):
    """Build list of intervals (start, end, n_states, kind, data) for exact DP."""
    sites = case['sites']
    intervals = []

    # Phase sets (size >= 2)
    phase_sets = {}
    for i, s in enumerate(sites):
        ph = s['phase']
        if ph is not None:
            phase_sets.setdefault(ph[0], []).append((i, ph[1]))
    for sid, members in sorted(phase_sets.items()):
        if len(members) >= 2:
            members.sort()
            cmap = {i: side for i, side in members}
            intervals.append({
                'start': members[0][0],
                'end': members[-1][0],
                'K': 2,
                'kind': 'phase',
                'init': np.array([1.0, 1.0], dtype=np.float64),
                'calls': cmap,
            })

    # Fragments
    for junk, calls in case['fragments']:
        junk = float(junk)
        k_states = 3 if junk > 0.0 else 2
        init = np.array([(1.0 - junk) * 0.5, (1.0 - junk) * 0.5, junk], dtype=np.float64) if junk > 0.0 else np.array([0.5, 0.5], dtype=np.float64)
        cmap = {idx: (bit, float(flip)) for idx, bit, flip in calls}
        intervals.append({
            'start': calls[0][0],
            'end': calls[-1][0],
            'K': k_states,
            'kind': 'frag',
            'init': init,
            'calls': cmap,
        })

    # Molecules
    for sample, junk, calls in case['molecules']:
        junk = float(junk)
        k_states = 3 if junk > 0.0 else 2
        init = np.array([(1.0 - junk) * 0.5, (1.0 - junk) * 0.5, junk], dtype=np.float64) if junk > 0.0 else np.array([0.5, 0.5], dtype=np.float64)
        cmap = {}
        for c_idx, (idx, bit, flip, sw) in enumerate(calls):
            cmap[idx] = (bit, float(flip), float(sw), c_idx > 0)
        intervals.append({
            'start': calls[0][0],
            'end': calls[-1][0],
            'K': k_states,
            'kind': 'mol',
            'sample': sample,
            'init': init,
            'calls': cmap,
        })

    return intervals


def _interval_emit(iv, site_i):
    """Return emission table of shape (4, 4, K) for (g, x, h) if site_i in iv['calls'], else None."""
    if site_i not in iv['calls']:
        return None
    K = iv['K']
    kind = iv['kind']
    if kind == 'phase':
        side = iv['calls'][site_i]
        # o=0 => Z == side; o=1 => Z == 1-side
        # x in {0,1} => Z=0; x in {2,3} => Z=1
        tbl = np.zeros((4, 4, 2), dtype=np.float64)
        for x in range(4):
            z = x >> 1
            tbl[:, x, z ^ side] = 1.0
        return tbl

    if kind == 'frag':
        bit, flip = iv['calls'][site_i]
        p_match = 1.0 - flip
        p_mis = flip
        tbl = np.empty((4, 4, K), dtype=np.float64)
        for x in range(4):
            z = x >> 1
            a0 = 1 - z
            a1 = z
            tbl[:, x, 0] = p_match if a0 == bit else p_mis
            tbl[:, x, 1] = p_match if a1 == bit else p_mis
        if K == 3:
            tbl[:, :, 2] = 0.5
        return tbl

    # Molecule
    bit, flip, sw, has_prev = iv['calls'][site_i]
    p_match = 1.0 - flip
    p_mis = flip
    sample = iv['sample']
    tbl = np.empty((4, 4, K), dtype=np.float64)
    if sample == 'P':
        for x in range(4):
            z = x >> 1
            tbl[:, x, 0] = p_match if (1 - z) == bit else p_mis
            tbl[:, x, 1] = p_match if z == bit else p_mis
    elif sample == 'M':
        e_ref = p_match if 0 == bit else p_mis
        e_alt = p_match if 1 == bit else p_mis
        tbl[:, :, 0] = e_ref
        tbl[:, 0, 0] = e_alt
        tbl[:, :, 1] = e_ref
    elif sample == 'F':
        e_ref = p_match if 0 == bit else p_mis
        e_alt = p_match if 1 == bit else p_mis
        tbl[:, :, 0] = e_ref
        tbl[:, 2, 0] = e_alt
        tbl[:, :, 1] = e_ref
    elif sample == 'S':
        e_ref = p_match if 0 == bit else p_mis
        e_alt = p_match if 1 == bit else p_mis
        for g in range(4):
            sm = (g >> 1) & 1
            sf = g & 1
            tbl[g, :, 0] = e_ref
            if sm:
                tbl[g, 0, 0] = e_alt
            tbl[g, :, 1] = e_ref
            if sf:
                tbl[g, 2, 1] = e_alt
    if K == 3:
        tbl[:, :, 2] = 0.5
    return tbl


def _apply_switches(arr, active_ids, intervals, site_i):
    """Apply molecule switches on leading-batch tensor arr of shape (..., S)."""
    lead_shape = arr.shape[:-1]
    dims = [intervals[iid]['K'] for iid in active_ids]
    if not dims:
        return arr
    # Check if any active interval has a switch at site_i
    sw_axes = []
    for ax, iid in enumerate(active_ids):
        iv = intervals[iid]
        if iv['kind'] == 'mol' and site_i in iv['calls']:
            _, _, sw, has_prev = iv['calls'][site_i]
            if has_prev and sw > 0.0:
                sw_axes.append((ax, sw, iv['K']))
    if not sw_axes:
        return arr
    t = arr.reshape(*lead_shape, *dims)
    n_lead = len(lead_shape)
    for ax, sw, K in sw_axes:
        full_ax = n_lead + ax
        if K == 2:
            mat = np.array([[1.0 - sw, sw], [sw, 1.0 - sw]], dtype=np.float64)
        else:
            mat = np.array([[1.0 - sw, sw, 0.0], [sw, 1.0 - sw, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        t = np.tensordot(t, mat, axes=([full_ax], [0]))
        t = np.moveaxis(t, -1, full_ax)
    return t.reshape(*lead_shape, -1)


def _expand_new(arr, new_ids, intervals):
    """Multiply arr of shape (..., S_in) by outer product of new_ids' init vectors."""
    if not new_ids:
        return arr
    init_vec = np.array([1.0], dtype=np.float64)
    for iid in new_ids:
        init_vec = np.kron(init_vec, intervals[iid]['init'])
    return (arr[..., :, None] * init_vec).reshape(*arr.shape[:-1], -1)


def _sum_out_ending(arr, active_ids, keep_mask, intervals):
    """Sum out axes where keep_mask is False from arr of shape (..., S)."""
    if all(keep_mask):
        return arr
    lead_shape = arr.shape[:-1]
    dims = [intervals[iid]['K'] for iid in active_ids]
    t = arr.reshape(*lead_shape, *dims)
    sum_axes = tuple(len(lead_shape) + ax for ax, keep in enumerate(keep_mask) if not keep)
    t = np.sum(t, axis=sum_axes)
    return t.reshape(*lead_shape, -1)


def _contract_new_backward(arr, in_ids, new_ids, intervals):
    """Contract trailing axes corresponding to new_ids with their init vectors."""
    if not new_ids:
        return arr
    init_vec = np.array([1.0], dtype=np.float64)
    for iid in new_ids:
        init_vec = np.kron(init_vec, intervals[iid]['init'])
    lead_shape = arr.shape[:-1]
    s_in = 1
    for iid in in_ids:
        s_in *= intervals[iid]['K']
    t = arr.reshape(*lead_shape, s_in, init_vec.size)
    return np.tensordot(t, init_vec, axes=([-1], [0]))


def _expand_ending_backward(arr, active_ids, keep_mask, intervals):
    """Broadcast arr of shape (..., S_out) back to (..., S_active) over ended intervals."""
    if all(keep_mask):
        return arr
    lead_shape = arr.shape[:-1]
    keep_dims = [intervals[iid]['K'] for iid, keep in zip(active_ids, keep_mask) if keep]
    full_dims = [intervals[iid]['K'] for iid in active_ids]
    shape_with_ones = list(lead_shape) + [d if keep else 1 for d, keep in zip(full_dims, keep_mask)]
    t = arr.reshape(*shape_with_ones)
    t = np.broadcast_to(t, list(lead_shape) + full_dims)
    return t.reshape(*lead_shape, -1)


def exact_dp_estimate(case, pairs):
    """Exact Bayesian posterior via interval-sweep forward-backward DP (treewidth <= 6)."""
    sites = case['sites']
    n = len(sites)
    affected = bool(case['affected'])
    w_site = _site_prior_and_read_loglik(case)
    intervals = _build_intervals(case)

    # Precompute interval lists per site
    in_ids_list = []
    new_ids_list = []
    act_ids_list = []
    keep_mask_list = []
    cur_in = []
    for i in range(n):
        new_ids = [iid for iid, iv in enumerate(intervals) if iv['start'] == i]
        act_ids = cur_in + new_ids
        keep_mask = [intervals[iid]['end'] > i for iid in act_ids]
        in_ids_list.append(cur_in)
        new_ids_list.append(new_ids)
        act_ids_list.append(act_ids)
        keep_mask_list.append(keep_mask)
        cur_in = [iid for iid, keep in zip(act_ids, keep_mask) if keep]

    # Build emission tensors E[i] of shape (4, 4, S_i) and E_sum[i] of shape (4, S_i)
    E_list = []
    E_sum_list = []
    for i in range(n):
        act_ids = act_ids_list[i]
        dims = [intervals[iid]['K'] for iid in act_ids]
        if not dims:
            E = w_site[i][:, :, None]  # (4, 4, 1)
        else:
            E = w_site[i].reshape(4, 4, *([1] * len(dims)))
            for ax, iid in enumerate(act_ids):
                tbl = _interval_emit(intervals[iid], i)
                if tbl is not None:
                    sh = [4, 4] + [1] * len(dims)
                    sh[2 + ax] = dims[ax]
                    E = E * tbl.reshape(sh)
            E = np.broadcast_to(E, (4, 4, *dims)).reshape(4, 4, -1).copy()
        E_list.append(E)
        E_sum_list.append(np.sum(E, axis=1))

    # Forward pass
    alpha_pre_list = [None] * n
    scales = np.ones(n, dtype=np.float64)
    alpha_in = np.full((4, 1), 0.25, dtype=np.float64)
    for i in range(n):
        a = _apply_switches(alpha_in, in_ids_list[i], intervals, i)
        a_pre = _expand_new(a, new_ids_list[i], intervals)
        alpha_pre_list[i] = a_pre
        a_post = a_pre * E_sum_list[i]
        a_out = _sum_out_ending(a_post, act_ids_list[i], keep_mask_list[i], intervals)
        sc = float(np.max(a_out))
        if sc <= 0.0:
            raise ValueError(f"Zero forward mass at site {i}")
        scales[i] = sc
        alpha_in = a_out / sc

    # Backward pass + single-site marginals
    beta_post_list = [None] * n
    origin = [0.0] * n
    beta_out = np.ones((4, 1), dtype=np.float64)
    for i in range(n - 1, -1, -1):
        b_post = _expand_ending_backward(beta_out, act_ids_list[i], keep_mask_list[i], intervals)
        beta_post_list[i] = b_post
        # Marginals at site i: M[g, x] = sum_s alpha_pre[g, s] * E[g, x, s] * b_post[g, s]
        ab = alpha_pre_list[i] * b_post  # (4, S_i)
        M = np.einsum('gs,gxs->gx', ab, E_list[i])
        tot = float(np.sum(M))
        origin[i] = min(1.0, max(0.0, float(np.sum(M[:, 2:4]) / tot)))

        if i > 0:
            b_pre = np.sum(E_list[i] * b_post[:, None, :], axis=1)  # (4, S_i)
            b_in = _contract_new_backward(b_pre, in_ids_list[i], new_ids_list[i], intervals)
            b_prev = _apply_switches(b_in, in_ids_list[i], intervals, i)
            beta_out = b_prev / scales[i - 1]

    if not pairs:
        return origin, []

    # Pairwise marginals grouped by left endpoint i
    by_i = {}
    for idx_pair, (i, j) in enumerate(pairs):
        by_i.setdefault(i, []).append((j, idx_pair))

    scores = [None] * len(pairs)
    for i, targets in by_i.items():
        targets_map = {j: idx_pair for j, idx_pair in targets}
        max_j = max(targets_map.keys())
        # Initial gamma at i: shape (4, 4, S_i) = alpha_pre[i][:, None, :] * E[i]
        g_post = alpha_pre_list[i][:, None, :] * E_list[i]
        gamma = _sum_out_ending(g_post, act_ids_list[i], keep_mask_list[i], intervals) / scales[i]
        for k in range(i + 1, max_j + 1):
            g_sw = _apply_switches(gamma, in_ids_list[k], intervals, k)
            g_pre = _expand_new(g_sw, new_ids_list[k], intervals)  # (4, 4, S_k)
            if k in targets_map:
                # Joint P[g, x_i, x_k]
                # g_pre: (g, x_i, s), E[k]: (g, x_k, s), beta_post[k]: (g, s)
                eb = E_list[k] * beta_post_list[k][:, None, :]  # (g, x_k, s)
                P = np.einsum('gis,gks->gik', g_pre, eb)
                tot = float(np.sum(P))
                P /= tot
                # trans: (x_i // 2) != (x_k // 2)
                p = float(np.sum(P[:, 0:2, 2:4]) + np.sum(P[:, 2:4, 0:2]))
                p_both = float(P[3, 0, 2] + P[3, 2, 0])
                q = p_both if affected else (p - p_both)
                # Clamp tiny fp noise
                p = min(1.0, max(0.0, p))
                q = min(p, max(0.0, q))
                scores[targets_map[k]] = [p, q]
            if k < max_j:
                g_post = g_pre * E_sum_list[k][:, None, :]
                gamma = _sum_out_ending(g_post, act_ids_list[k], keep_mask_list[k], intervals) / scales[k]

    return origin, scores


def ref_releases(case, marks, partners):
    """Reference releases() strictly from CONTRACT.md."""
    events = []
    # History per pair (i, j): (seen_mask_i, seen_mask_j, max_star_i, max_star_j, qualified_before)
    hist = {}
    rounds = case['rounds']
    for t, rnd in enumerate(rounds):
        if not rnd['green']:
            continue
        mt = marks[t]
        ratings = rnd['ratings']
        for i, j in partners:
            mi = mt[i]
            mj = mt[j]
            if mi <= 0 or mj <= 0 or ((mi | mj) & 6) == 0:
                continue
            si = ratings[i][1] if (mi & 4) else 0
            sj = ratings[j][1] if (mj & 4) else 0
            prev = hist.get((i, j))
            if prev is None:
                events.append([t, i, j])
                hist[(i, j)] = (mi, mj, si, sj)
            else:
                pmi, pmj, psi, psj = prev
                if (mi & ~pmi) or (mj & ~pmj) or (si > psi) or (sj > psj):
                    events.append([t, i, j])
                hist[(i, j)] = (pmi | mi, pmj | mj, max(psi, si), max(psj, sj))
    events.sort()
    return events


def ref_dispatch(case, marks, events, pairs, scores):
    """Reference dispatch() strictly from CONTRACT.md."""
    rounds = case['rounds']
    t = len(rounds) - 1
    rnd = rounds[t]
    slots = int(rnd['slots'])
    if slots <= 0 or not rnd['green']:
        return []

    used_sites = set()
    for wave_orders in case['orders']:
        for i, j in wave_orders:
            used_sites.add(i)
            used_sites.add(j)

    pair_events = {}
    for w, i, j in events:
        pair_events.setdefault((i, j), []).append(w)

    score_map = {tuple(p): sc for p, sc in zip(pairs, scores, strict=True)}
    mt = marks[t]

    elig = []  # list of (priority, [i, j])
    for (i, j), ev_waves in sorted(pair_events.items()):
        if i in used_sites or j in used_sites:
            continue
        # Must qualify NOW at wave t
        mi, mj = mt[i], mt[j]
        if mi <= 0 or mj <= 0 or ((mi | mj) & 6) == 0:
            continue
        ev_waves_sorted = sorted(ev_waves)
        if ev_waves_sorted[-1] < t - 2:
            continue
        # Find start f of most recent consecutive group (gap <= 2)
        k = len(ev_waves_sorted) - 1
        while k > 0 and ev_waves_sorted[k] - ev_waves_sorted[k - 1] <= 2:
            k -= 1
        f = ev_waves_sorted[k]
        q = float(score_map[(i, j)][1])
        b = (1 if (mi & 4) else 0) + (1 if (mj & 4) else 0)
        x = math.floor(1000.0 * q + 0.5)
        prio = (t - f + 1) * (1 + b) * (10000 + x * (1000 - x))
        elig.append((prio, [i, j]))

    if not elig:
        return []

    # Maximize sum of priorities over vertex-disjoint subsets of size <= slots, tie-break lex smallest list
    best_sum = 0
    best_list = []

    # Size 1
    for p1, e1 in elig:
        cand = [e1]
        if p1 > best_sum or (p1 == best_sum and cand < best_list):
            best_sum = p1
            best_list = cand

    # Size 2
    if slots >= 2 and len(elig) >= 2:
        m = len(elig)
        for a in range(m):
            p1, e1 = elig[a]
            i1, j1 = e1
            for b_idx in range(a + 1, m):
                p2, e2 = elig[b_idx]
                i2, j2 = e2
                if i1 == i2 or i1 == j2 or j1 == i2 or j1 == j2:
                    continue
                s = p1 + p2
                cand = [e1, e2]  # already sorted since elig is sorted by (i, j)
                if s > best_sum or (s == best_sum and cand < best_list):
                    best_sum = s
                    best_list = cand

    return best_list
