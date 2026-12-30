"""Independent exact solvers (brute-force + sweep-line HMM) strictly from CONTRACT.md."""
from __future__ import annotations
import math
import numpy as np
from numba import njit

# Rack assignment order from CONTRACT.md:
# 0: MFS, 1: MSF, 2: FMS, 3: FSM, 4: SMF, 5: SFM
# Channel m maps to sample RACK_PERMS[a, m] where 0=M, 1=F, 2=S
RACK_PERMS = np.array([
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
], dtype=np.int64)


def _binom_pmf_no_comb(d: int, k: int, r: float) -> float:
    if d == 0:
        return 1.0
    return (r ** k) * ((1.0 - r) ** (d - k))


def _log_binom_no_comb(d: int, k: int, r: float) -> float:
    if d == 0:
        return 0.0
    return k * math.log(r) + (d - k) * math.log(1.0 - r)


def _logsumexp(arr: list[float]) -> float:
    m = max(arr)
    if m == -math.inf:
        return -math.inf
    return m + math.log(sum(math.exp(x - m) for x in arr))


def brute_force_estimate(case: dict, pairs: list[tuple[int, int]]):
    """Exact brute-force enumeration over all compatible Z vectors.
    Requires <= 6 unconfirmed sites (or small total number of unconfirmed sites).
    Completely independent of the sweep-line HMM solver.
    """
    sites = case['sites']
    n = len(sites)
    has_rack = ('rack' in sites[0]) and (sites[0]['rack'] is not None)
    affected = bool(case['affected'])
    fragments = case.get('fragments', [])
    molecules = case.get('molecules', [])
    has_focus = 'focus' in case and case['focus'] is not None
    focus = list(case['focus']) if has_focus else []

    unconf = [i for i, st in enumerate(sites) if st['confirmed'] == '']
    if len(unconf) > 10:
        raise ValueError(f"Too many unconfirmed sites for brute force: {len(unconf)}")

    # Pre-parse phase constraints
    phase_groups: dict[int, list[tuple[int, int]]] = {}
    for i, st in enumerate(sites):
        ph = st['phase']
        if ph is not None:
            phase_groups.setdefault(int(ph[0]), []).append((i, int(ph[1])))

    # Precompute site-level read + rack log-likelihoods for each (i, z, d, sm, sf)
    # Wait: molecules with M/F/S couple D across sites!
    # For brute-force exactness: identify sites that are touched by M, F, or S molecules.
    # For sites NOT touched by M/F/S molecules, D_i is independent across sites conditional on (Z, S_M, S_F, A)!
    # Even simpler for brute force: enumerate D_i jointly ONLY for sites touched by M/F/S molecules
    # AND/OR marginalize D_i inside the rack HMM!
    # Wait: if a site is covered by an M/F/S molecule, D_i couples rack_i and molecule!
    # So for complete brute-force exactness (when N_unconf <= 6), we can enumerate ALL (Z_i, D_i) for unconfirmed sites!
    # Wait: if len(unconf) <= 6, there are at most 4^6 = 4096 (Z, D) states for unconfirmed sites!
    # Let's check: 4096 * 4 (S_M, S_F) = 16,384 states! Super fast in Python for audit blocks!
    if len(unconf) > 6:
        raise ValueError("brute_force_estimate requires <= 6 unconfirmed sites")

    # Enumerate valid (Z, D) assignments for all n sites
    # Confirmed sites have fixed (z, d=0).
    fixed_z = [0 if st['confirmed'] == 'M' else (1 if st['confirmed'] == 'F' else -1) for st in sites]

    # Build valid Z vectors first (checking phase constraints)
    valid_z_list = []
    for mask in range(1 << len(unconf)):
        z = list(fixed_z)
        for bit_idx, site_idx in enumerate(unconf):
            z[site_idx] = (mask >> bit_idx) & 1
        ok = True
        for members in phase_groups.values():
            ref_i, ref_s = members[0]
            orient = z[ref_i] ^ ref_s
            for mi, ms in members[1:]:
                if (z[mi] ^ ms) != orient:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            valid_z_list.append(tuple(z))

    # Fragment log-likelihood depends only on Z
    frag_ll_by_z = {}
    for z in valid_z_list:
        ll = 0.0
        for junk, calls in fragments:
            L = len(calls)
            p0 = 1.0
            p1 = 1.0
            for idx, bit, flip in calls:
                zi = z[idx]
                # T=0 maternal: alt = 1 - zi; T=1 paternal: alt = zi
                p0 *= (1.0 - flip) if bit == (1 - zi) else flip
                p1 *= (1.0 - flip) if bit == zi else flip
            prob = junk * (0.5 ** L) + 0.5 * (1.0 - junk) * (p0 + p1)
            if prob <= 0.0:
                ll = -math.inf
                break
            ll += math.log(prob)
        frag_ll_by_z[z] = ll

    # Helper: exact molecule likelihood given full (z, d, sm, sf)
    def mol_loglik(mol, z, d, sm, sf) -> float:
        sample, junk, calls = mol
        L = len(calls)
        # Forward over clean template T in {0, 1}
        a0 = 0.5
        a1 = 0.5
        for c_idx, (idx, bit, flip, sw) in enumerate(calls):
            if c_idx > 0:
                n0 = a0 * (1.0 - sw) + a1 * sw
                n1 = a1 * (1.0 - sw) + a0 * sw
                a0, a1 = n0, n1
            zi = z[idx]
            di = d[idx]
            if sample == 'P':
                alt0 = 1 - zi
                alt1 = zi
            elif sample == 'M':
                alt0 = 1 if (zi == 0 and di == 0) else 0
                alt1 = 0
            elif sample == 'F':
                alt0 = 1 if (zi == 1 and di == 0) else 0
                alt1 = 0
            else:  # 'S'
                alt0 = 1 if (zi == 0 and di == 0 and sm == 1) else 0
                alt1 = 1 if (zi == 1 and di == 0 and sf == 1) else 0
            e0 = (1.0 - flip) if bit == alt0 else flip
            e1 = (1.0 - flip) if bit == alt1 else flip
            a0 *= e0
            a1 *= e1
        clean_p = a0 + a1
        prob = junk * (0.5 ** L) + (1.0 - junk) * clean_p
        return math.log(prob) if prob > 0.0 else -math.inf

    # Helper: exact rack HMM log-likelihood given full (z, d, sm, sf)
    def rack_loglik(z, d, sm, sf) -> float:
        if not has_rack:
            return 0.0
        # Forward over A in {0..5} in scaled probability space
        log_scale = 0.0
        alpha = [1.0 / 6.0] * 6
        for i, st in enumerate(sites):
            reset, qc, channels = st['rack']
            if i > 0:
                s_all = sum(alpha)
                alpha = [(1.0 - reset) * alpha[a] + (reset / 6.0) * s_all for a in range(6)]
            zi, di = z[i], d[i]
            cM = 1 if (zi == 0 and di == 0) else 0
            cF = 1 if (zi == 1 and di == 0) else 0
            cS = 1 if ((zi == 0 and di == 0 and sm == 1) or (zi == 1 and di == 0 and sf == 1)) else 0
            carr = (cM, cF, cS)
            bias = st['bias']
            err = st['error']
            # Compute max log emission across a=0..5 for numerical stability at depth 250
            log_em = []
            for a in range(6):
                le = math.log(qc[a])
                for m in range(3):
                    dm, km = channels[m]
                    if dm > 0:
                        r = bias if carr[RACK_PERMS[a, m]] else err
                        le += km * math.log(r) + (dm - km) * math.log(1.0 - r)
                log_em.append(le)
            mx = max(log_em)
            log_scale += mx
            new_alpha = [alpha[a] * math.exp(log_em[a] - mx) for a in range(6)]
            s_new = sum(new_alpha)
            if s_new == 0.0:
                return -math.inf
            log_scale += math.log(s_new)
            alpha = [v / s_new for v in new_alpha]
        return log_scale

    # Which unconfirmed sites have dn > 0?
    dn_sites = [i for i in unconf if sites[i]['dn'] > 0.0]

    # Collect log-weights for every valid (sm, sf, z, d)
    states = []
    log_weights = []

    for z in valid_z_list:
        f_ll = frag_ll_by_z[z]
        if f_ll == -math.inf:
            continue
        # P-only molecules depend only on z
        p_mol_ll = 0.0
        zero_d = [0] * n
        for mol in molecules:
            if mol[0] == 'P':
                mll = mol_loglik(mol, z, zero_d, 0, 0)
                if mll == -math.inf:
                    p_mol_ll = -math.inf
                    break
                p_mol_ll += mll
        if p_mol_ll == -math.inf:
            continue

        for dmask in range(1 << len(dn_sites)):
            d = [0] * n
            log_prior_d = 0.0
            for b_idx, s_idx in enumerate(dn_sites):
                dn_val = sites[s_idx]['dn']
                if (dmask >> b_idx) & 1:
                    d[s_idx] = 1
                    log_prior_d += math.log(dn_val)
                else:
                    log_prior_d += math.log(1.0 - dn_val)
            d_tup = tuple(d)

            # M and F molecules depend only on (z, d)
            mf_mol_ll = 0.0
            for mol in molecules:
                if mol[0] in ('M', 'F'):
                    mll = mol_loglik(mol, z, d_tup, 0, 0)
                    if mll == -math.inf:
                        mf_mol_ll = -math.inf
                        break
                    mf_mol_ll += mll
            if mf_mol_ll == -math.inf:
                continue

            # M and F ordinary reads depend only on (z, d)
            mf_read_ll = 0.0
            for i, st in enumerate(sites):
                bias = st['bias']
                err = st['error']
                cM = 1 if (z[i] == 0 and d[i] == 0) else 0
                cF = 1 if (z[i] == 1 and d[i] == 0) else 0
                dM, kM = st['reads'][0]
                dF, kF = st['reads'][1]
                if dM > 0:
                    r = bias if cM else err
                    mf_read_ll += kM * math.log(r) + (dM - kM) * math.log(1.0 - r)
                if dF > 0:
                    r = bias if cF else err
                    mf_read_ll += kF * math.log(r) + (dF - kF) * math.log(1.0 - r)

            for sm in (0, 1):
                for sf in (0, 1):
                    # S molecules
                    s_mol_ll = 0.0
                    for mol in molecules:
                        if mol[0] == 'S':
                            mll = mol_loglik(mol, z, d_tup, sm, sf)
                            if mll == -math.inf:
                                s_mol_ll = -math.inf
                                break
                            s_mol_ll += mll
                    if s_mol_ll == -math.inf:
                        continue
                    # S ordinary reads
                    s_read_ll = 0.0
                    for i, st in enumerate(sites):
                        dS, kS = st['reads'][2]
                        if dS > 0:
                            cS = 1 if ((z[i] == 0 and d[i] == 0 and sm == 1) or
                                       (z[i] == 1 and d[i] == 0 and sf == 1)) else 0
                            r = st['bias'] if cS else st['error']
                            s_read_ll += kS * math.log(r) + (dS - kS) * math.log(1.0 - r)
                    r_ll = rack_loglik(z, d_tup, sm, sf)
                    if r_ll == -math.inf:
                        continue
                    total_ll = log_prior_d + f_ll + p_mol_ll + mf_mol_ll + s_mol_ll + mf_read_ll + s_read_ll + r_ll
                    states.append((sm, sf, z, d_tup))
                    log_weights.append(total_ll)

    if not log_weights:
        raise ValueError("Zero probability model input in brute_force_estimate")
    lse = _logsumexp(log_weights)
    probs = [math.exp(lw - lse) for lw in log_weights]

    origin = [0.0] * n
    for pr, (sm, sf, z, d) in zip(probs, states):
        for i in range(n):
            if z[i] == 1:
                origin[i] += pr

    scores = []
    for i, j in pairs:
        p = 0.0
        q = 0.0
        for pr, (sm, sf, z, d) in zip(probs, states):
            if z[i] != z[j]:
                p += pr
                sib_both = (sm == 1 and sf == 1 and d[i] == 0 and d[j] == 0)
                concordant = sib_both if affected else (not sib_both)
                if concordant:
                    q += pr
        scores.append([p, q])

    if has_focus:
        K = len(focus)
        law = [0.0] * (1 << K)
        for pr, (sm, sf, z, d) in zip(probs, states):
            h = 0
            for k, fi in enumerate(focus):
                if z[fi]:
                    h |= (1 << k)
            law[h] += pr
        return origin, scores, law
    return origin, scores


# =====================================================================
# Fast Exact Sweep-Line HMM Solver (arbitrary N <= 56, overlap <= 6)
# =====================================================================

@njit(cache=True)
def _hmm_core_for_s(
    n_sites: int,
    has_rack: bool,
    rack_reset: np.ndarray,      # (N,)
    site_read_logw: np.ndarray,  # (N, 4) log(prior(z,d) * reads_lik) for zd in {0:(0,0), 1:(0,1), 2:(1,0), 3:(1,1)}
    rack_logw: np.ndarray,       # (N, 6, 4) log(qc[a] * channels_lik)
    # Intervals: M total intervals (phase sets, fragments, molecules)
    iv_type: np.ndarray,         # (M,) 0=phase, 1=frag, 2=molP, 3=molM, 4=molF, 5=molS
    iv_start: np.ndarray,        # (M,)
    iv_end: np.ndarray,          # (M,)
    iv_nstates: np.ndarray,      # (M,) 2 or 3
    iv_junk: np.ndarray,         # (M,)
    # Per-site interval calls: CSR-like arrays
    # For each site i and each interval m covering i:
    # We pre-encode site-active interval lists!
    act_offsets: np.ndarray,     # (N+1,)
    act_ids: np.ndarray,         # active interval IDs at each site i
    # Call lookup: (M, N) -> call index or -1
    iv_has_call: np.ndarray,     # (M, N) int8 (0/1)
    iv_call_bit: np.ndarray,     # (M, N) int8 (for phase: side; for frag/mol: bit)
    iv_call_flip: np.ndarray,    # (M, N) float64
    iv_call_sw: np.ndarray,      # (M, N) float64
    sm: int,
    sf: int,
    pairs_i: np.ndarray,         # (P,)
    pairs_j: np.ndarray,         # (P,)
    focus_idx: np.ndarray,       # (K,)
):
    """Exact sweep-line forward-backward for a fixed (sm, sf).
    Returns:
        logZ: float64
        origin_num: (N,) sum_state P(state, Z_i=1) / Z_s
        pair_p_num: (P,)
        pair_q_both_num: (P,) P(Z_i != Z_j, D_i=0, D_j=0 | s)
        law_logZ: (2^K,) log P(data, Z_focus=h | s)  (empty if K==0)
    """
    n_rack = 6 if has_rack else 1

    # Compute state counts and strides per site
    state_counts = np.empty(n_sites, dtype=np.int64)
    for i in range(n_sites):
        cnt = n_rack
        for p in range(act_offsets[i], act_offsets[i + 1]):
            cnt *= iv_nstates[act_ids[p]]
        state_counts[i] = cnt

    max_states = 1
    for i in range(n_sites):
        if state_counts[i] > max_states:
            max_states = state_counts[i]

    # Precompute site emission matrices W[i, state, zd] (scaled by site_max_log[i])
    # Wait: storing (N, max_states, 4) float64: 56 * 4374 * 4 * 8 = 7.8 MB max (typically < 1 MB)!
    W = np.zeros((n_sites, max_states, 4), dtype=np.float64)
    W_sum = np.zeros((n_sites, max_states), dtype=np.float64)
    site_log_shift = np.zeros(n_sites, dtype=np.float64)

    for i in range(n_sites):
        n_act = act_offsets[i + 1] - act_offsets[i]
        ids = act_ids[act_offsets[i]:act_offsets[i + 1]]
        cnt = state_counts[i]

        # Find max log weight over (a, zd) for site read + rack to avoid overflow/underflow
        mx = -1e300
        for a in range(n_rack):
            for zd in range(4):
                v = site_read_logw[i, zd]
                if v > -1e200:
                    if has_rack:
                        v += rack_logw[i, a, zd]
                    if v > mx:
                        mx = v
        if mx < -1e200:
            mx = 0.0
        site_log_shift[i] = mx

        # Precompute base weight (a, zd)
        base_w = np.zeros((n_rack, 4), dtype=np.float64)
        for a in range(n_rack):
            for zd in range(4):
                v = site_read_logw[i, zd]
                if v > -1e200:
                    if has_rack:
                        v += rack_logw[i, a, zd]
                    base_w[a, zd] = math.exp(v - mx)

        # Decode each active interval state for st in 0..cnt-1
        # Layout: state = a * prod(nstates) + mixed-radix(ids[0..n_act-1])
        # Better: rack is the LOWEST radix (stride 1) so rack transitions are contiguous!
        # Let's make rack the FASTEST-varying axis: state = iv_code * n_rack + a!
        # And iv_code uses mixed radix over ids[0..n_act-1] (ids[0] most significant or least significant).
        # Let's make ids[k] have radix iv_nstates[ids[k]], with ids[0] stride n_rack, etc.
        strides = np.empty(n_act, dtype=np.int64)
        st_rad = np.empty(n_act, dtype=np.int64)
        cur = n_rack
        for k in range(n_act):
            strides[k] = cur
            st_rad[k] = iv_nstates[ids[k]]
            cur *= st_rad[k]

        # Precompute per-active-interval emission factor em[k, u, zd]
        em = np.ones((n_act, 3, 4), dtype=np.float64)
        for k in range(n_act):
            m = ids[k]
            t = iv_type[m]
            if iv_has_call[m, i] == 0:
                continue
            bit = iv_call_bit[m, i]
            fl = iv_call_flip[m, i]
            if t == 0:  # phase set: u in {0, 1} is orientation; Z_i must equal bit ^ u
                for u in range(2):
                    req_z = bit ^ u
                    for zd in range(4):
                        zi = zd >> 1
                        em[k, u, zd] = 1.0 if zi == req_z else 0.0
            else:
                # u == 2 is junk (if nstates == 3)
                if st_rad[k] == 3:
                    for zd in range(4):
                        em[k, 2, zd] = 0.5
                for u in range(2):
                    for zd in range(4):
                        zi = zd >> 1
                        di = zd & 1
                        if t == 1 or t == 2:  # frag or molP
                            alt = (1 - zi) if u == 0 else zi
                        elif t == 3:  # molM
                            alt = (1 if (zi == 0 and di == 0) else 0) if u == 0 else 0
                        elif t == 4:  # molF
                            alt = (1 if (zi == 1 and di == 0) else 0) if u == 0 else 0
                        else:  # t == 5: molS
                            if u == 0:
                                alt = 1 if (zi == 0 and di == 0 and sm == 1) else 0
                            else:
                                alt = 1 if (zi == 1 and di == 0 and sf == 1) else 0
                        em[k, u, zd] = (1.0 - fl) if bit == alt else fl

        # Fill W[i, state, zd]
        n_iv_codes = cnt // n_rack
        for iv_code in range(n_iv_codes):
            # Product of emissions across active intervals for each zd
            iv_em0 = 1.0
            iv_em1 = 1.0
            iv_em2 = 1.0
            iv_em3 = 1.0
            tmp = iv_code
            for k in range(n_act):
                r = st_rad[k]
                u = tmp % r
                tmp //= r
                iv_em0 *= em[k, u, 0]
                iv_em1 *= em[k, u, 1]
                iv_em2 *= em[k, u, 2]
                iv_em3 *= em[k, u, 3]
            base_idx = iv_code * n_rack
            for a in range(n_rack):
                st_idx = base_idx + a
                w0 = base_w[a, 0] * iv_em0
                w1 = base_w[a, 1] * iv_em1
                w2 = base_w[a, 2] * iv_em2
                w3 = base_w[a, 3] * iv_em3
                W[i, st_idx, 0] = w0
                W[i, st_idx, 1] = w1
                W[i, st_idx, 2] = w2
                W[i, st_idx, 3] = w3
                W_sum[i, st_idx] = w0 + w1 + w2 + w3

    # Helper macro-like transition from site i-1 to site i:
    # Given vector v_prev (length state_counts[i-1]), compute v_curr (length state_counts[i])
    # Step A: Marginalize intervals in active(i-1) \ active(i)
    # Step B: Apply molecule switches at site i for kept intervals that have a call at site i with sw > 0
    # Step C: Apply rack transition at site i (if has_rack)
    # Step D: Introduce new intervals in active(i) \ active(i-1) with their initial weights!

    # Precompute initial prior at site 0 (before emission)
    alpha = np.zeros((n_sites, max_states), dtype=np.float64)
    scale = np.zeros(n_sites, dtype=np.float64)

    # Site 0 prior
    n_act0 = act_offsets[1] - act_offsets[0]
    ids0 = act_ids[act_offsets[0]:act_offsets[1]]
    cnt0 = state_counts[0]
    n_iv0 = cnt0 // n_rack
    for iv_code in range(n_iv0):
        pr = 1.0 / n_rack
        tmp = iv_code
        for k in range(n_act0):
            m = ids0[k]
            r = iv_nstates[m]
            u = tmp % r
            tmp //= r
            if iv_type[m] != 0:  # frag or mol
                jk = iv_junk[m]
                if u == 2:
                    pr *= jk
                else:
                    pr *= 0.5 * (1.0 - jk)
        base_idx = iv_code * n_rack
        for a in range(n_rack):
            alpha[0, base_idx + a] = pr * W_sum[0, base_idx + a]

    s0 = 0.0
    for st in range(cnt0):
        s0 += alpha[0, st]
    if s0 <= 0.0:
        return (-1e300, np.zeros(n_sites), np.zeros(len(pairs_i)),
                np.zeros(len(pairs_i)), np.full(1 << len(focus_idx), -1e300))
    scale[0] = s0
    inv_s0 = 1.0 / s0
    for st in range(cnt0):
        alpha[0, st] *= inv_s0

    # Precompute transition metadata for each step i = 1..n_sites-1
    # Because n_act <= 6, we can precompute for each step i:
    # - kept_pos_prev[k], kept_pos_curr[k], kept_rad[k], kept_sw[k]
    # - new_pos_curr[k], new_rad[k], new_w[k, 3]
    # Let's do a direct step function inside a loop!
    # Forward pass i = 1..n_sites-1
    for i in range(1, n_sites):
        n_prev = act_offsets[i] - act_offsets[i - 1]
        ids_prev = act_ids[act_offsets[i - 1]:act_offsets[i]]
        n_curr = act_offsets[i + 1] - act_offsets[i]
        ids_curr = act_ids[act_offsets[i]:act_offsets[i + 1]]

        # Map each prev interval to curr position (-1 if ended)
        prev_to_curr = np.full(n_prev, -1, dtype=np.int64)
        curr_is_new = np.ones(n_curr, dtype=np.int8)
        for kp in range(n_prev):
            mp = ids_prev[kp]
            for kc in range(n_curr):
                if ids_curr[kc] == mp:
                    prev_to_curr[kp] = kc
                    curr_is_new[kc] = 0
                    break

        # Strides for curr iv_code
        curr_rad = np.empty(n_curr, dtype=np.int64)
        curr_stride = np.empty(n_curr, dtype=np.int64)
        cs = 1
        for kc in range(n_curr):
            curr_rad[kc] = iv_nstates[ids_curr[kc]]
            curr_stride[kc] = cs
            cs *= curr_rad[kc]
        n_iv_curr = cs

        prev_rad = np.empty(n_prev, dtype=np.int64)
        for kp in range(n_prev):
            prev_rad[kp] = iv_nstates[ids_prev[kp]]
        n_iv_prev = state_counts[i - 1] // n_rack

        # Step A: marginalize dropped intervals into intermediate array over kept-only space
        # Actually, we can project directly into curr_iv_code with new intervals set to 0!
        # Let's check: size of kept space <= n_iv_curr <= 729.
        # Build buf1 of size n_iv_curr * n_rack (initially 0)
        buf = np.zeros(state_counts[i], dtype=np.float64)
        for iv_p in range(n_iv_prev):
            iv_c_base = 0
            tmp = iv_p
            for kp in range(n_prev):
                u = tmp % prev_rad[kp]
                tmp //= prev_rad[kp]
                kc = prev_to_curr[kp]
                if kc >= 0:
                    iv_c_base += u * curr_stride[kc]
            p_off = iv_p * n_rack
            c_off = iv_c_base * n_rack
            for a in range(n_rack):
                buf[c_off + a] += alpha[i - 1, p_off + a]

        # Step B: apply molecule switches along each kept axis kc that has sw > 0 at site i
        for kc in range(n_curr):
            if curr_is_new[kc] == 0:
                m = ids_curr[kc]
                if iv_type[m] >= 2 and iv_has_call[m, i] == 1:
                    sw = iv_call_sw[m, i]
                    if sw > 0.0:
                        # Only states u=0 and u=1 mix; u=2 unchanged!
                        # Loop over all iv_c with digit[kc] == 0 and all new axes == 0
                        stride_k = curr_stride[kc] * n_rack
                        rad_k = curr_rad[kc]
                        block = stride_k * rad_k
                        for outer in range(0, state_counts[i], block):
                            for inner in range(stride_k):
                                idx0 = outer + inner
                                idx1 = idx0 + stride_k
                                v0 = buf[idx0]
                                v1 = buf[idx1]
                                if v0 != 0.0 or v1 != 0.0:
                                    buf[idx0] = v0 * (1.0 - sw) + v1 * sw
                                    buf[idx1] = v1 * (1.0 - sw) + v0 * sw

        # Step C: introduce new intervals along each new axis kc
        for kc in range(n_curr):
            if curr_is_new[kc] == 1:
                m = ids_curr[kc]
                stride_k = curr_stride[kc] * n_rack
                rad_k = curr_rad[kc]
                block = stride_k * rad_k
                if iv_type[m] == 0:
                    w0, w1, w2 = 1.0, 1.0, 0.0
                else:
                    jk = iv_junk[m]
                    w0 = 0.5 * (1.0 - jk)
                    w1 = 0.5 * (1.0 - jk)
                    w2 = jk
                for outer in range(0, state_counts[i], block):
                    for inner in range(stride_k):
                        idx0 = outer + inner
                        v = buf[idx0]
                        if v != 0.0:
                            buf[idx0] = v * w0
                            buf[idx0 + stride_k] = v * w1
                            if rad_k == 3:
                                buf[idx0 + 2 * stride_k] = v * w2

        # Step D: apply rack transition + multiply by W_sum[i]
        if has_rack:
            r = rack_reset[i]
            omr = 1.0 - r
            r6 = r / 6.0
            for iv_c in range(n_iv_curr):
                off = iv_c * 6
                s_r = (buf[off] + buf[off + 1] + buf[off + 2] +
                       buf[off + 3] + buf[off + 4] + buf[off + 5])
                add = r6 * s_r
                for a in range(6):
                    alpha[i, off + a] = (omr * buf[off + a] + add) * W_sum[i, off + a]
        else:
            for st in range(state_counts[i]):
                alpha[i, st] = buf[st] * W_sum[i, st]

        si = 0.0
        for st in range(state_counts[i]):
            si += alpha[i, st]
        if si <= 0.0:
            return (-1e300, np.zeros(n_sites), np.zeros(len(pairs_i)),
                    np.zeros(len(pairs_i)), np.full(1 << len(focus_idx), -1e300))
        scale[i] = si
        inv_si = 1.0 / si
        for st in range(state_counts[i]):
            alpha[i, st] *= inv_si

    # Total logZ for this (sm, sf)
    logZ = 0.0
    for i in range(n_sites):
        logZ += site_log_shift[i] + math.log(scale[i])

    # Backward pass: beta[i, st] = P(obs_{i+1..N-1} | state_i = st) / prod_{t=i+1..N-1} (exp(shift_t) * scale_t)
    beta = np.zeros((n_sites, max_states), dtype=np.float64)
    for st in range(state_counts[n_sites - 1]):
        beta[n_sites - 1, st] = 1.0

    for i in range(n_sites - 1, 0, -1):
        # Multiply beta[i] by W_sum[i] / scale[i]
        cnt_i = state_counts[i]
        inv_si = 1.0 / scale[i]
        buf = np.empty(cnt_i, dtype=np.float64)
        for st in range(cnt_i):
            buf[st] = beta[i, st] * W_sum[i, st] * inv_si

        n_prev = act_offsets[i] - act_offsets[i - 1]
        ids_prev = act_ids[act_offsets[i - 1]:act_offsets[i]]
        n_curr = act_offsets[i + 1] - act_offsets[i]
        ids_curr = act_ids[act_offsets[i]:act_offsets[i + 1]]

        prev_to_curr = np.full(n_prev, -1, dtype=np.int64)
        curr_is_new = np.ones(n_curr, dtype=np.int8)
        for kp in range(n_prev):
            mp = ids_prev[kp]
            for kc in range(n_curr):
                if ids_curr[kc] == mp:
                    prev_to_curr[kp] = kc
                    curr_is_new[kc] = 0
                    break

        curr_rad = np.empty(n_curr, dtype=np.int64)
        curr_stride = np.empty(n_curr, dtype=np.int64)
        cs = 1
        for kc in range(n_curr):
            curr_rad[kc] = iv_nstates[ids_curr[kc]]
            curr_stride[kc] = cs
            cs *= curr_rad[kc]
        n_iv_curr = cs

        prev_rad = np.empty(n_prev, dtype=np.int64)
        for kp in range(n_prev):
            prev_rad[kp] = iv_nstates[ids_prev[kp]]
        n_iv_prev = state_counts[i - 1] // n_rack

        # Adjoint of Step D: rack transition (symmetric!)
        if has_rack:
            r = rack_reset[i]
            omr = 1.0 - r
            r6 = r / 6.0
            for iv_c in range(n_iv_curr):
                off = iv_c * 6
                s_r = (buf[off] + buf[off + 1] + buf[off + 2] +
                       buf[off + 3] + buf[off + 4] + buf[off + 5])
                add = r6 * s_r
                for a in range(6):
                    buf[off + a] = omr * buf[off + a] + add

        # Adjoint of Step C: contract new intervals with their initial weights into digit[kc]=0
        for kc in range(n_curr - 1, -1, -1):
            if curr_is_new[kc] == 1:
                m = ids_curr[kc]
                stride_k = curr_stride[kc] * n_rack
                rad_k = curr_rad[kc]
                block = stride_k * rad_k
                if iv_type[m] == 0:
                    w0, w1, w2 = 1.0, 1.0, 0.0
                else:
                    jk = iv_junk[m]
                    w0 = 0.5 * (1.0 - jk)
                    w1 = 0.5 * (1.0 - jk)
                    w2 = jk
                for outer in range(0, cnt_i, block):
                    for inner in range(stride_k):
                        idx0 = outer + inner
                        val = buf[idx0] * w0 + buf[idx0 + stride_k] * w1
                        if rad_k == 3:
                            val += buf[idx0 + 2 * stride_k] * w2
                        buf[idx0] = val

        # Adjoint of Step B: molecule switches (symmetric!)
        for kc in range(n_curr - 1, -1, -1):
            if curr_is_new[kc] == 0:
                m = ids_curr[kc]
                if iv_type[m] >= 2 and iv_has_call[m, i] == 1:
                    sw = iv_call_sw[m, i]
                    if sw > 0.0:
                        stride_k = curr_stride[kc] * n_rack
                        rad_k = curr_rad[kc]
                        block = stride_k * rad_k
                        for outer in range(0, cnt_i, block):
                            for inner in range(stride_k):
                                idx0 = outer + inner
                                idx1 = idx0 + stride_k
                                v0 = buf[idx0]
                                v1 = buf[idx1]
                                buf[idx0] = v0 * (1.0 - sw) + v1 * sw
                                buf[idx1] = v1 * (1.0 - sw) + v0 * sw

        # Adjoint of Step A: broadcast kept space to prev space
        for iv_p in range(n_iv_prev):
            iv_c_base = 0
            tmp = iv_p
            for kp in range(n_prev):
                u = tmp % prev_rad[kp]
                tmp //= prev_rad[kp]
                kc = prev_to_curr[kp]
                if kc >= 0:
                    iv_c_base += u * curr_stride[kc]
            p_off = iv_p * n_rack
            c_off = iv_c_base * n_rack
            for a in range(n_rack):
                beta[i - 1, p_off + a] = buf[c_off + a]

    # Compute exact single-site origin posteriors P(Z_i = 1 | s)
    # Note: alpha[i, st] already includes W_sum[i, st], and alpha[i] * beta[i] sums to 1.0!
    # Replacing W_sum[i, st] with W[i, st, 2] + W[i, st, 3] gives exact P(Z_i = 1 | s)!
    origin_s = np.zeros(n_sites, dtype=np.float64)
    for i in range(n_sites):
        num = 0.0
        for st in range(state_counts[i]):
            ws = W_sum[i, st]
            if ws > 0.0:
                num += (alpha[i, st] * beta[i, st] / ws) * (W[i, st, 2] + W[i, st, 3])
        origin_s[i] = num

    # Compute exact pairwise posteriors for all pairs (i, j)
    n_pairs = len(pairs_i)
    pair_p_s = np.zeros(n_pairs, dtype=np.float64)
    pair_qb_s = np.zeros(n_pairs, dtype=np.float64)  # P(Z_i != Z_j, D_i=0, D_j=0 | s)

    if n_pairs > 0:
        # Group pairs by left endpoint i
        need_qb = (sm == 1 and sf == 1)
        n_tracks = 4 if need_qb else 2
        # Track 0: Z_i=0 (all D_i), Track 1: Z_i=1 (all D_i)
        # Track 2: Z_i=0, D_i=0,    Track 3: Z_i=1, D_i=0
        for left_i in range(n_sites):
            max_j = -1
            for pidx in range(n_pairs):
                if pairs_i[pidx] == left_i and pairs_j[pidx] > max_j:
                    max_j = pairs_j[pidx]
            if max_j < 0:
                continue

            # Initialize tagged forward vectors at left_i
            cnt_l = state_counts[left_i]
            cur_v = np.zeros((n_tracks, max_states), dtype=np.float64)
            for st in range(cnt_l):
                ws = W_sum[left_i, st]
                if ws > 0.0:
                    base = alpha[left_i, st] / ws
                    cur_v[0, st] = base * (W[left_i, st, 0] + W[left_i, st, 1])
                    cur_v[1, st] = base * (W[left_i, st, 2] + W[left_i, st, 3])
                    if need_qb:
                        cur_v[2, st] = base * W[left_i, st, 0]
                        cur_v[3, st] = base * W[left_i, st, 2]

            # Propagate from left_i + 1 to max_j
            for i in range(left_i + 1, max_j + 1):
                n_prev = act_offsets[i] - act_offsets[i - 1]
                ids_prev = act_ids[act_offsets[i - 1]:act_offsets[i]]
                n_curr = act_offsets[i + 1] - act_offsets[i]
                ids_curr = act_ids[act_offsets[i]:act_offsets[i + 1]]

                prev_to_curr = np.full(n_prev, -1, dtype=np.int64)
                curr_is_new = np.ones(n_curr, dtype=np.int8)
                for kp in range(n_prev):
                    mp = ids_prev[kp]
                    for kc in range(n_curr):
                        if ids_curr[kc] == mp:
                            prev_to_curr[kp] = kc
                            curr_is_new[kc] = 0
                            break

                curr_rad = np.empty(n_curr, dtype=np.int64)
                curr_stride = np.empty(n_curr, dtype=np.int64)
                cs = 1
                for kc in range(n_curr):
                    curr_rad[kc] = iv_nstates[ids_curr[kc]]
                    curr_stride[kc] = cs
                    cs *= curr_rad[kc]
                n_iv_curr = cs

                prev_rad = np.empty(n_prev, dtype=np.int64)
                for kp in range(n_prev):
                    prev_rad[kp] = iv_nstates[ids_prev[kp]]
                n_iv_prev = state_counts[i - 1] // n_rack
                cnt_i = state_counts[i]
                inv_si = 1.0 / scale[i]

                nxt_v = np.zeros((n_tracks, cnt_i), dtype=np.float64)
                for iv_p in range(n_iv_prev):
                    iv_c_base = 0
                    tmp = iv_p
                    for kp in range(n_prev):
                        u = tmp % prev_rad[kp]
                        tmp //= prev_rad[kp]
                        kc = prev_to_curr[kp]
                        if kc >= 0:
                            iv_c_base += u * curr_stride[kc]
                    p_off = iv_p * n_rack
                    c_off = iv_c_base * n_rack
                    for tr in range(n_tracks):
                        for a in range(n_rack):
                            nxt_v[tr, c_off + a] += cur_v[tr, p_off + a]

                # Switches
                for kc in range(n_curr):
                    if curr_is_new[kc] == 0:
                        m = ids_curr[kc]
                        if iv_type[m] >= 2 and iv_has_call[m, i] == 1:
                            sw = iv_call_sw[m, i]
                            if sw > 0.0:
                                stride_k = curr_stride[kc] * n_rack
                                rad_k = curr_rad[kc]
                                block = stride_k * rad_k
                                for tr in range(n_tracks):
                                    for outer in range(0, cnt_i, block):
                                        for inner in range(stride_k):
                                            idx0 = outer + inner
                                            idx1 = idx0 + stride_k
                                            v0 = nxt_v[tr, idx0]
                                            v1 = nxt_v[tr, idx1]
                                            nxt_v[tr, idx0] = v0 * (1.0 - sw) + v1 * sw
                                            nxt_v[tr, idx1] = v1 * (1.0 - sw) + v0 * sw

                # New intervals
                for kc in range(n_curr):
                    if curr_is_new[kc] == 1:
                        m = ids_curr[kc]
                        stride_k = curr_stride[kc] * n_rack
                        rad_k = curr_rad[kc]
                        block = stride_k * rad_k
                        if iv_type[m] == 0:
                            w0, w1, w2 = 1.0, 1.0, 0.0
                        else:
                            jk = iv_junk[m]
                            w0 = 0.5 * (1.0 - jk)
                            w1 = 0.5 * (1.0 - jk)
                            w2 = jk
                        for tr in range(n_tracks):
                            for outer in range(0, cnt_i, block):
                                for inner in range(stride_k):
                                    idx0 = outer + inner
                                    v = nxt_v[tr, idx0]
                                    if v != 0.0:
                                        nxt_v[tr, idx0] = v * w0
                                        nxt_v[tr, idx0 + stride_k] = v * w1
                                        if rad_k == 3:
                                            nxt_v[tr, idx0 + 2 * stride_k] = v * w2

                # Rack transition
                if has_rack:
                    r = rack_reset[i]
                    omr = 1.0 - r
                    r6 = r / 6.0
                    for tr in range(n_tracks):
                        for iv_c in range(n_iv_curr):
                            off = iv_c * 6
                            s_r = (nxt_v[tr, off] + nxt_v[tr, off + 1] + nxt_v[tr, off + 2] +
                                   nxt_v[tr, off + 3] + nxt_v[tr, off + 4] + nxt_v[tr, off + 5])
                            add = r6 * s_r
                            for a in range(6):
                                nxt_v[tr, off + a] = omr * nxt_v[tr, off + a] + add

                # Check if any pair ends at j == i!
                # Note: BEFORE multiplying by W_sum[i], nxt_v[tr, st] * W[i, st, zd] * beta[i, st] * inv_si
                # sums to exact P(track, zd_i | s)!
                for pidx in range(n_pairs):
                    if pairs_i[pidx] == left_i and pairs_j[pidx] == i:
                        p_val = 0.0
                        qb_val = 0.0
                        for st in range(cnt_i):
                            bi = beta[i, st] * inv_si
                            if bi != 0.0:
                                wz0 = W[i, st, 0] + W[i, st, 1]
                                wz1 = W[i, st, 2] + W[i, st, 3]
                                p_val += bi * (nxt_v[0, st] * wz1 + nxt_v[1, st] * wz0)
                                if need_qb:
                                    qb_val += bi * (nxt_v[2, st] * W[i, st, 2] + nxt_v[3, st] * W[i, st, 0])
                        pair_p_s[pidx] = p_val
                        pair_qb_s[pidx] = qb_val

                # Now multiply by W_sum[i] * inv_si for next step
                if i < max_j:
                    for tr in range(n_tracks):
                        for st in range(cnt_i):
                            cur_v[tr, st] = nxt_v[tr, st] * W_sum[i, st] * inv_si

    # Compute exact focus joint law if K > 0
    K = len(focus_idx)
    law_prob_s = np.zeros(1 << K, dtype=np.float64)
    if K > 0:
        # Map site -> focus bit k (-1 if not focus)
        site_to_fk = np.full(n_sites, -1, dtype=np.int64)
        for k in range(K):
            site_to_fk[focus_idx[k]] = k
        first_f = focus_idx[0]
        last_f = focus_idx[K - 1]
        # Start from alpha[first_f] divided by W_sum[first_f] and propagate active focus bitmasks!
        # Wait: even simpler! Only grow the batch dimension as we pass each focus site:
        # Before focus_idx[0]: 1 vector (alpha[first_f] / W_sum[first_f])
        # After focus_idx[0]: 2 vectors
        # After focus_idx[1]: 4 vectors ... up to 2^K vectors at focus_idx[K-1]!
        # Dot with beta[last_f] at last_f! That's 100% exact and super fast!
        cnt_f0 = state_counts[first_f]
        cur_f = np.zeros((1 << K, max_states), dtype=np.float64)
        for st in range(cnt_f0):
            ws = W_sum[first_f, st]
            if ws > 0.0:
                base = alpha[first_f, st] / ws
                cur_f[0, st] = base * (W[first_f, st, 0] + W[first_f, st, 1])
                cur_f[1, st] = base * (W[first_f, st, 2] + W[first_f, st, 3])
        n_f_states = 2

        for i in range(first_f + 1, last_f + 1):
            n_prev = act_offsets[i] - act_offsets[i - 1]
            ids_prev = act_ids[act_offsets[i - 1]:act_offsets[i]]
            n_curr = act_offsets[i + 1] - act_offsets[i]
            ids_curr = act_ids[act_offsets[i]:act_offsets[i + 1]]

            prev_to_curr = np.full(n_prev, -1, dtype=np.int64)
            curr_is_new = np.ones(n_curr, dtype=np.int8)
            for kp in range(n_prev):
                mp = ids_prev[kp]
                for kc in range(n_curr):
                    if ids_curr[kc] == mp:
                        prev_to_curr[kp] = kc
                        curr_is_new[kc] = 0
                        break

            curr_rad = np.empty(n_curr, dtype=np.int64)
            curr_stride = np.empty(n_curr, dtype=np.int64)
            cs = 1
            for kc in range(n_curr):
                curr_rad[kc] = iv_nstates[ids_curr[kc]]
                curr_stride[kc] = cs
                cs *= curr_rad[kc]
            n_iv_curr = cs

            prev_rad = np.empty(n_prev, dtype=np.int64)
            for kp in range(n_prev):
                prev_rad[kp] = iv_nstates[ids_prev[kp]]
            n_iv_prev = state_counts[i - 1] // n_rack
            cnt_i = state_counts[i]
            inv_si = 1.0 / scale[i]

            nxt_f = np.zeros((n_f_states, cnt_i), dtype=np.float64)
            for iv_p in range(n_iv_prev):
                iv_c_base = 0
                tmp = iv_p
                for kp in range(n_prev):
                    u = tmp % prev_rad[kp]
                    tmp //= prev_rad[kp]
                    kc = prev_to_curr[kp]
                    if kc >= 0:
                        iv_c_base += u * curr_stride[kc]
                p_off = iv_p * n_rack
                c_off = iv_c_base * n_rack
                for h in range(n_f_states):
                    for a in range(n_rack):
                        nxt_f[h, c_off + a] += cur_f[h, p_off + a]

            for kc in range(n_curr):
                if curr_is_new[kc] == 0:
                    m = ids_curr[kc]
                    if iv_type[m] >= 2 and iv_has_call[m, i] == 1:
                        sw = iv_call_sw[m, i]
                        if sw > 0.0:
                            stride_k = curr_stride[kc] * n_rack
                            rad_k = curr_rad[kc]
                            block = stride_k * rad_k
                            for h in range(n_f_states):
                                for outer in range(0, cnt_i, block):
                                    for inner in range(stride_k):
                                        idx0 = outer + inner
                                        idx1 = idx0 + stride_k
                                        v0 = nxt_f[h, idx0]
                                        v1 = nxt_f[h, idx1]
                                        nxt_f[h, idx0] = v0 * (1.0 - sw) + v1 * sw
                                        nxt_f[h, idx1] = v1 * (1.0 - sw) + v0 * sw

            for kc in range(n_curr):
                if curr_is_new[kc] == 1:
                    m = ids_curr[kc]
                    stride_k = curr_stride[kc] * n_rack
                    rad_k = curr_rad[kc]
                    block = stride_k * rad_k
                    if iv_type[m] == 0:
                        w0, w1, w2 = 1.0, 1.0, 0.0
                    else:
                        jk = iv_junk[m]
                        w0 = 0.5 * (1.0 - jk)
                        w1 = 0.5 * (1.0 - jk)
                        w2 = jk
                    for h in range(n_f_states):
                        for outer in range(0, cnt_i, block):
                            for inner in range(stride_k):
                                idx0 = outer + inner
                                v = nxt_f[h, idx0]
                                if v != 0.0:
                                    nxt_f[h, idx0] = v * w0
                                    nxt_f[h, idx0 + stride_k] = v * w1
                                    if rad_k == 3:
                                        nxt_f[h, idx0 + 2 * stride_k] = v * w2

            if has_rack:
                r = rack_reset[i]
                omr = 1.0 - r
                r6 = r / 6.0
                for h in range(n_f_states):
                    for iv_c in range(n_iv_curr):
                        off = iv_c * 6
                        s_r = (nxt_f[h, off] + nxt_f[h, off + 1] + nxt_f[h, off + 2] +
                               nxt_f[h, off + 3] + nxt_f[h, off + 4] + nxt_f[h, off + 5])
                        add = r6 * s_r
                        for a in range(6):
                            nxt_f[h, off + a] = omr * nxt_f[h, off + a] + add

            fk = site_to_fk[i]
            if fk >= 0:
                # Split each h into (h, h | (1 << fk))
                bit_add = 1 << fk
                for h in range(n_f_states):
                    h1 = h | bit_add
                    for st in range(cnt_i):
                        v = nxt_f[h, st] * inv_si
                        cur_f[h, st] = v * (W[i, st, 0] + W[i, st, 1])
                        cur_f[h1, st] = v * (W[i, st, 2] + W[i, st, 3])
                n_f_states *= 2
            else:
                for h in range(n_f_states):
                    for st in range(cnt_i):
                        cur_f[h, st] = nxt_f[h, st] * W_sum[i, st] * inv_si

        # Dot with beta[last_f]
        cnt_fl = state_counts[last_f]
        for h in range(1 << K):
            acc = 0.0
            for st in range(cnt_fl):
                acc += cur_f[h, st] * beta[last_f, st]
            law_prob_s[h] = acc

    return logZ, origin_s, pair_p_s, pair_qb_s, law_prob_s


def exact_hmm_estimate(case: dict, pairs: list[tuple[int, int]]):
    """Exact sweep-line HMM estimator for arbitrary block size N <= 56."""
    sites = case['sites']
    n = len(sites)
    has_rack = ('rack' in sites[0]) and (sites[0]['rack'] is not None)
    affected = bool(case['affected'])
    fragments = case.get('fragments', [])
    molecules = case.get('molecules', [])
    has_focus = 'focus' in case and case['focus'] is not None
    focus = list(case['focus']) if has_focus else []

    # Collect intervals: phase sets (size >= 2), fragments, molecules
    phase_groups: dict[int, list[tuple[int, int]]] = {}
    for i, st in enumerate(sites):
        ph = st['phase']
        if ph is not None:
            phase_groups.setdefault(int(ph[0]), []).append((i, int(ph[1])))

    iv_list = []  # (type, start, end, nstates, junk, calls)
    for members in phase_groups.values():
        if len(members) >= 2:
            members.sort()
            iv_list.append((0, members[0][0], members[-1][0], 2, 0.0, members))

    for junk, calls in fragments:
        ns = 3 if junk > 0.0 else 2
        iv_list.append((1, calls[0][0], calls[-1][0], ns, float(junk), calls))

    sample_map = {'P': 2, 'M': 3, 'F': 4, 'S': 5}
    for sample, junk, calls in molecules:
        ns = 3 if junk > 0.0 else 2
        iv_list.append((sample_map[sample], calls[0][0], calls[-1][0], ns, float(junk), calls))

    M = len(iv_list)
    iv_type = np.zeros(M, dtype=np.int64)
    iv_start = np.zeros(M, dtype=np.int64)
    iv_end = np.zeros(M, dtype=np.int64)
    iv_nstates = np.zeros(M, dtype=np.int64)
    iv_junk = np.zeros(M, dtype=np.float64)
    iv_has_call = np.zeros((M, n), dtype=np.int8)
    iv_call_bit = np.zeros((M, n), dtype=np.int8)
    iv_call_flip = np.zeros((M, n), dtype=np.float64)
    iv_call_sw = np.zeros((M, n), dtype=np.float64)

    for m, (tp, s0, e0, ns, jk, calls) in enumerate(iv_list):
        iv_type[m] = tp
        iv_start[m] = s0
        iv_end[m] = e0
        iv_nstates[m] = ns
        iv_junk[m] = jk
        if tp == 0:
            for idx, side in calls:
                iv_has_call[m, idx] = 1
                iv_call_bit[m, idx] = side
        elif tp == 1:
            for idx, bit, fl in calls:
                iv_has_call[m, idx] = 1
                iv_call_bit[m, idx] = bit
                iv_call_flip[m, idx] = fl
        else:
            for idx, bit, fl, sw in calls:
                iv_has_call[m, idx] = 1
                iv_call_bit[m, idx] = bit
                iv_call_flip[m, idx] = fl
                iv_call_sw[m, idx] = sw

    # Build active interval CSR arrays
    act_offsets = np.zeros(n + 1, dtype=np.int64)
    act_ids_list = []
    for i in range(n):
        act_offsets[i] = len(act_ids_list)
        for m in range(M):
            if iv_start[m] <= i <= iv_end[m]:
                act_ids_list.append(m)
    act_offsets[n] = len(act_ids_list)
    act_ids = np.array(act_ids_list, dtype=np.int64)

    rack_reset = np.zeros(n, dtype=np.float64)
    if has_rack:
        for i, st in enumerate(sites):
            rack_reset[i] = float(st['rack'][0])

    pairs_i = np.array([p[0] for p in pairs], dtype=np.int64)
    pairs_j = np.array([p[1] for p in pairs], dtype=np.int64)
    focus_idx = np.array(focus, dtype=np.int64)

    logZs = np.full(4, -1e300, dtype=np.float64)
    origins = np.zeros((4, n), dtype=np.float64)
    pair_ps = np.zeros((4, len(pairs)), dtype=np.float64)
    pair_qbs = np.zeros((4, len(pairs)), dtype=np.float64)
    laws = np.zeros((4, 1 << len(focus)), dtype=np.float64) if has_focus else np.zeros((4, 0), dtype=np.float64)

    for s_idx, (sm, sf) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        site_read_logw = np.full((n, 4), -1e300, dtype=np.float64)
        rack_logw = np.zeros((n, 6, 4), dtype=np.float64)
        for i, st in enumerate(sites):
            conf = st['confirmed']
            dn = float(st['dn'])
            bias = float(st['bias'])
            err = float(st['error'])
            lb = math.log(bias)
            l1b = math.log(1.0 - bias)
            le = math.log(err)
            l1e = math.log(1.0 - err)
            dM, kM = st['reads'][0]
            dF, kF = st['reads'][1]
            dS, kS = st['reads'][2]

            for zd in range(4):
                zi = zd >> 1
                di = zd & 1
                if conf == 'M' and (zi != 0 or di != 0):
                    continue
                if conf == 'F' and (zi != 1 or di != 0):
                    continue
                if di == 1 and dn == 0.0:
                    continue
                lp = -math.log(2.0) + (math.log(dn) if di == 1 else math.log(1.0 - dn))
                cM = 1 if (zi == 0 and di == 0) else 0
                cF = 1 if (zi == 1 and di == 0) else 0
                cS = 1 if ((zi == 0 and di == 0 and sm == 1) or (zi == 1 and di == 0 and sf == 1)) else 0
                if dM > 0:
                    lp += (kM * lb + (dM - kM) * l1b) if cM else (kM * le + (dM - kM) * l1e)
                if dF > 0:
                    lp += (kF * lb + (dF - kF) * l1b) if cF else (kF * le + (dF - kF) * l1e)
                if dS > 0:
                    lp += (kS * lb + (dS - kS) * l1b) if cS else (kS * le + (dS - kS) * l1e)
                site_read_logw[i, zd] = lp

                if has_rack:
                    qc = st['rack'][1]
                    ch = st['rack'][2]
                    carr = (cM, cF, cS)
                    for a in range(6):
                        rl = math.log(qc[a])
                        for m in range(3):
                            dm, km = ch[m]
                            if dm > 0:
                                if carr[RACK_PERMS[a, m]]:
                                    rl += km * lb + (dm - km) * l1b
                                else:
                                    rl += km * le + (dm - km) * l1e
                        rack_logw[i, a, zd] = rl

        lz, ori_s, pp_s, pqb_s, law_s = _hmm_core_for_s(
            n, has_rack, rack_reset, site_read_logw, rack_logw,
            iv_type, iv_start, iv_end, iv_nstates, iv_junk,
            act_offsets, act_ids, iv_has_call, iv_call_bit, iv_call_flip, iv_call_sw,
            sm, sf, pairs_i, pairs_j, focus_idx,
        )
        logZs[s_idx] = lz
        origins[s_idx] = ori_s
        pair_ps[s_idx] = pp_s
        pair_qbs[s_idx] = pqb_s
        if has_focus:
            laws[s_idx] = law_s

    mx = float(np.max(logZs))
    if mx <= -1e200:
        raise ValueError("Zero probability model input in exact_hmm_estimate")
    ws = np.exp(logZs - mx)
    ws /= np.sum(ws)

    origin = [float(np.clip(np.dot(ws, origins[:, i]), 0.0, 1.0)) for i in range(n)]
    scores = []
    for k in range(len(pairs)):
        p = float(np.clip(np.dot(ws, pair_ps[:, k]), 0.0, 1.0))
        p_both = float(ws[3] * pair_qbs[3, k])
        q = p_both if affected else (p - p_both)
        q = float(np.clip(q, 0.0, p))
        scores.append([p, q])

    if has_focus:
        law_arr = np.dot(ws, laws)
        law_arr = np.clip(law_arr, 0.0, 1.0)
        s_law = float(np.sum(law_arr))
        if s_law > 0.0:
            law_arr /= s_law
        return origin, scores, [float(v) for v in law_arr]
    return origin, scores
