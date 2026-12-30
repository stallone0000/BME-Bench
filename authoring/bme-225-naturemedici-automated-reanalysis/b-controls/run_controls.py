"""Private Role B wrong-control & independent-reference suite runner."""
import json
import os
import shutil
import subprocess
import tempfile

TASK_DIR = '/data/shared/benchmarks/bme-bench/tasks/bme-225-naturemedici-automated-reanalysis'
ENV_DIR = os.path.join(TASK_DIR, 'environment')
TESTS_DIR = os.path.join(TASK_DIR, 'tests')
CONTROLS_DIR = '/data/shared/benchmarks/bme-bench/authoring/bme-225-naturemedici-automated-reanalysis/b-controls'
IMAGE = 'bmebench-b-bme-225-naturemedici-automated-reanalysis:verify'


RELEASES_EXACT = """
def releases(case, marks, partners):
    rounds = case['rounds']
    out = []
    hist = {}
    for t, rnd in enumerate(rounds):
        if not rnd['green']:
            continue
        m_t = marks[t]
        ratings_t = rnd['ratings']
        for pair in partners:
            i, j = pair
            mi, mj = m_t[i], m_t[j]
            if mi <= 0 or mj <= 0 or ((mi | mj) & 6) == 0:
                continue
            si = ratings_t[i][1] if (mi & 4) else 0
            sj = ratings_t[j][1] if (mj & 4) else 0
            if pair not in hist:
                hist[pair] = [mi, mj, si, sj]
                out.append([t, i, j])
            else:
                bi, bj, msi, msj = hist[pair]
                unseen = ((mi & ~bi) != 0) or ((mj & ~bj) != 0)
                new_star = (si > msi) or (sj > msj)
                if unseen or new_star:
                    out.append([t, i, j])
                hist[pair][0] = bi | mi
                hist[pair][1] = bj | mj
                if si > msi:
                    hist[pair][2] = si
                if sj > msj:
                    hist[pair][3] = sj
    out.sort()
    return out
"""


ESTIMATE_EXACT = """
import math as _math
import numpy as _np

def _binom_ll(d, k, r):
    return 0.0 if d == 0 else (k * _math.log(r) + (d - k) * _math.log(1.0 - r))

def estimate(case, pairs):
    sites = case['sites']
    n = len(sites)
    affected = bool(case['affected'])
    frags = case['fragments']

    psi = _np.zeros((4, n, 2), dtype=_np.float64)
    rho = _np.zeros((4, n, 2), dtype=_np.float64)
    for i, st in enumerate(sites):
        (dm, km), (df, kf), (db, kb) = st['reads']
        b, e, dn = st['bias'], st['error'], st['dn']
        conf = st['confirmed']
        llm0, llm1 = _binom_ll(dm, km, e), _binom_ll(dm, km, b)
        llf0, llf1 = _binom_ll(df, kf, e), _binom_ll(df, kf, b)
        llb0, llb1 = _binom_ll(db, kb, e), _binom_ll(db, kb, b)
        terms = []
        raw_i = _np.full((4, 2), -_math.inf)
        raw_d = _np.full((4, 2), -_math.inf)
        for s_idx, (sm, sf) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
            for z in (0, 1):
                if (conf == 'M' and z == 1) or (conf == 'F' and z == 0):
                    continue
                li = (0.0 if conf else _math.log(1.0 - dn)) + (
                    llm1 + llf0 + (llb1 if sm else llb0) if z == 0 else llm0 + llf1 + (llb1 if sf else llb0)
                )
                raw_i[s_idx, z] = li
                terms.append(li)
                if not conf and dn > 0.0:
                    ld = _math.log(dn) + llm0 + llf0 + llb0
                    raw_d[s_idx, z] = ld
                    terms.append(ld)
        ms = max(terms)
        for s_idx in range(4):
            for z in (0, 1):
                wi = _math.exp(raw_i[s_idx, z] - ms) if raw_i[s_idx, z] > -_math.inf else 0.0
                wd = _math.exp(raw_d[s_idx, z] - ms) if raw_d[s_idx, z] > -_math.inf else 0.0
                tot = wi + wd
                psi[s_idx, i, z] = tot
                rho[s_idx, i, z] = (wi / tot) if tot > 0.0 else 0.0

    phase_by_r = [[] for _ in range(n)]
    pg = {}
    for i, st in enumerate(sites):
        if st['phase'] is not None:
            pg.setdefault(st['phase'][0], []).append((i, st['phase'][1]))
    for grp in pg.values():
        for k in range(1, len(grp)):
            u, cu = grp[k - 1]
            v, cv = grp[k]
            phase_by_r[v].append((v - u, cu ^ cv))

    frags_by_r = [[] for _ in range(n)]
    for junk, calls in frags:
        r = calls[-1][0]
        frags_by_r[r].append((junk, [(r - idx, bit, fl) for idx, bit, fl in calls]))

    F = []
    for t in range(n):
        wt = min(t, 6)
        nw = 1 << (wt + 1)
        w_idx = _np.arange(nw, dtype=_np.int32)
        ft = _np.ones(nw, dtype=_np.float64)
        for d, diff in phase_by_r[t]:
            ft *= (((w_idx & 1) ^ ((w_idx >> d) & 1)) == diff)
        for junk, rel_calls in frags_by_r[t]:
            m = len(rel_calls)
            l1 = _np.ones(nw, dtype=_np.float64)
            l0 = _np.ones(nw, dtype=_np.float64)
            for d, bit, fl in rel_calls:
                zu = (w_idx >> d) & 1
                l1 *= _np.where(zu == bit, 1.0 - fl, fl)
                l0 *= _np.where((1 - zu) == bit, 1.0 - fl, fl)
            ft *= junk * (0.5 ** m) + (1.0 - junk) * 0.5 * (l1 + l0)
        F.append(ft)

    alpha = [None] * n
    log_z_s = _np.zeros(4, dtype=_np.float64)
    scale_t = _np.zeros((4, n), dtype=_np.float64)
    prev = _np.ones((4, 1), dtype=_np.float64)
    for t in range(n):
        ft = F[t]
        w_mat = _np.empty((4, ft.shape[0]), dtype=_np.float64)
        w_mat[:, 0::2] = prev * psi[:, t, 0:1]
        w_mat[:, 1::2] = prev * psi[:, t, 1:2]
        w_mat *= ft[None, :]
        curr = w_mat if t < 6 else (w_mat[:, :64] + w_mat[:, 64:])
        sc = curr.sum(axis=1)
        for s_idx in range(4):
            if sc[s_idx] > 0.0:
                curr[s_idx] /= sc[s_idx]
                log_z_s[s_idx] += _math.log(sc[s_idx])
                scale_t[s_idx, t] = sc[s_idx]
            else:
                log_z_s[s_idx] = -_math.inf
                scale_t[s_idx, t] = 0.0
        alpha[t] = curr
        prev = curr

    max_lz = float(_np.max(log_z_s))
    w_s = _np.array([_math.exp(lz - max_lz) if lz > -_math.inf else 0.0 for lz in log_z_s])
    p_s = w_s / w_s.sum()

    beta = [None] * n
    beta[n - 1] = _np.ones((4, alpha[n - 1].shape[1]), dtype=_np.float64)
    for t in range(n - 1, 0, -1):
        b_next = beta[t]
        ft = F[t]
        bw = (b_next * ft[None, :]) if t < 6 else (_np.concatenate([b_next, b_next], axis=1) * ft[None, :])
        b_prev = bw[:, 0::2] * psi[:, t, 0:1] + bw[:, 1::2] * psi[:, t, 1:2]
        sc = scale_t[:, t:t + 1]
        b_prev = _np.where(sc > 0.0, b_prev / _np.where(sc > 0.0, sc, 1.0), 0.0)
        beta[t - 1] = b_prev

    origin = [float(_np.clip(_np.dot(p_s, (alpha[t][:, 1::2] * beta[t][:, 1::2]).sum(axis=1)), 0.0, 1.0)) for t in range(n)]
    if not pairs:
        return origin, []

    pairs_by_i = {}
    for k, (i, j) in enumerate(pairs):
        pairs_by_i.setdefault(i, []).append((j, k))
    p_out = _np.zeros(len(pairs), dtype=_np.float64)
    q_out = _np.zeros(len(pairs), dtype=_np.float64)
    for i, targets in pairs_by_i.items():
        max_j = max(j for j, _ in targets)
        tmap = {}
        for j, k in targets:
            tmap.setdefault(j, []).append(k)
        ai = alpha[i]
        v = _np.zeros((2, 4, ai.shape[1]), dtype=_np.float64)
        v[0, :, 0::2] = ai[:, 0::2]
        v[1, :, 1::2] = ai[:, 1::2]
        for t in range(i + 1, max_j + 1):
            ft = F[t]
            w_mat = _np.empty((2, 4, ft.shape[0]), dtype=_np.float64)
            w_mat[:, :, 0::2] = v * psi[None, :, t, 0:1]
            w_mat[:, :, 1::2] = v * psi[None, :, t, 1:2]
            w_mat *= ft[None, None, :]
            v = w_mat if t < 6 else (w_mat[:, :, :64] + w_mat[:, :, 64:])
            sc = scale_t[:, t:t + 1]
            v = _np.where(sc[None, :, :] > 0.0, v / _np.where(sc[None, :, :] > 0.0, sc, 1.0), 0.0)
            if t in tmap:
                bj = beta[t]
                p01_s = (v[0, :, 1::2] * bj[:, 1::2]).sum(axis=1)
                p10_s = (v[1, :, 0::2] * bj[:, 0::2]).sum(axis=1)
                ptrans_s = p01_s + p10_s
                pv = float(_np.clip(_np.dot(p_s, ptrans_s), 0.0, 1.0))
                b01 = rho[3, i, 0] * rho[3, t, 1]
                b10 = rho[3, i, 1] * rho[3, t, 0]
                if affected:
                    qv = float(_np.clip(p_s[3] * (p01_s[3] * b01 + p10_s[3] * b10), 0.0, pv))
                else:
                    q3 = p01_s[3] * (1.0 - b01) + p10_s[3] * (1.0 - b10)
                    qv = float(_np.clip(
                        p_s[0] * ptrans_s[0] + p_s[1] * ptrans_s[1] + p_s[2] * ptrans_s[2] + p_s[3] * q3,
                        0.0, pv
                    ))
                for k in tmap[t]:
                    p_out[k] = pv
                    q_out[k] = qv
    scores = [[float(p_out[k]), float(q_out[k])] for k in range(len(pairs))]
    return origin, scores
"""


# Control 3: Decoupled / Static naive (exact per-site parental + phase sets, NO fragments, static sibling prior 0.25/0.75)
ESTIMATE_DECOUPLED_STATIC = """
import math as _math
import numpy as _np

def _binom_ll(d, k, r):
    return 0.0 if d == 0 else (k * _math.log(r) + (d - k) * _math.log(1.0 - r))

def estimate(case, pairs):
    sites = case['sites']
    n = len(sites)
    affected = bool(case['affected'])
    # Per-site parental-only log-likelihoods
    ll = _np.zeros((n, 2), dtype=_np.float64)
    for i, st in enumerate(sites):
        (dm, km), (df, kf), _ = st['reads']
        b, e, dn, conf = st['bias'], st['error'], st['dn'], st['confirmed']
        lm0, lm1 = _binom_ll(dm, km, e), _binom_ll(dm, km, b)
        lf0, lf1 = _binom_ll(df, kf, e), _binom_ll(df, kf, b)
        for z in (0, 1):
            if (conf == 'M' and z == 1) or (conf == 'F' and z == 0):
                ll[i, z] = -1e18
            else:
                li = (0.0 if conf else _math.log(1.0 - dn)) + (lm1 + lf0 if z == 0 else lm0 + lf1)
                if not conf and dn > 0:
                    ld = _math.log(dn) + lm0 + lf0
                    m = max(li, ld)
                    ll[i, z] = m + _math.log(_math.exp(li - m) + _math.exp(ld - m))
                else:
                    ll[i, z] = li
    # Pool across phase sets only (ignoring fragments and sibling)
    pg = {}
    for i, st in enumerate(sites):
        if st['phase'] is not None:
            pg.setdefault(st['phase'][0], []).append((i, st['phase'][1]))
    origin = [0.5] * n
    assigned = set()
    for grp in pg.values():
        s0 = sum(ll[i, side] for i, side in grp)
        s1 = sum(ll[i, 1 - side] for i, side in grp)
        m = max(s0, s1)
        w0, w1 = _math.exp(s0 - m), _math.exp(s1 - m)
        p_flip = w1 / (w0 + w1)
        for i, side in grp:
            origin[i] = float(p_flip if side == 0 else (1.0 - p_flip))
            assigned.add(i)
    for i in range(n):
        if i not in assigned:
            m = max(ll[i, 0], ll[i, 1])
            w0, w1 = _math.exp(ll[i, 0] - m), _math.exp(ll[i, 1] - m)
            origin[i] = float(w1 / (w0 + w1))
    scores = []
    for i, j in pairs:
        pi, pj = sites[i]['phase'], sites[j]['phase']
        u, v = origin[i], origin[j]
        if pi is not None and pj is not None and pi[0] == pj[0]:
            p = 1.0 if pi[1] != pj[1] else 0.0
        else:
            p = u * (1.0 - v) + (1.0 - u) * v
        q = p * (0.25 if affected else 0.75)
        scores.append([float(p), float(q)])
    return origin, scores
"""


# Control 4: Strong Competent Baseline 1 (Exact width-6 banded phasing + 2-stage sibling estimation)
ESTIMATE_STRONG_2STAGE = """
import math as _math
import numpy as _np

def _binom_ll(d, k, r):
    return 0.0 if d == 0 else (k * _math.log(r) + (d - k) * _math.log(1.0 - r))

def estimate(case, pairs):
    sites = case['sites']
    n = len(sites)
    affected = bool(case['affected'])
    frags = case['fragments']

    psi = _np.zeros((n, 2), dtype=_np.float64)
    rho_par = _np.zeros((n, 2), dtype=_np.float64)
    for i, st in enumerate(sites):
        (dm, km), (df, kf), _ = st['reads']
        b, e, dn, conf = st['bias'], st['error'], st['dn'], st['confirmed']
        llm0, llm1 = _binom_ll(dm, km, e), _binom_ll(dm, km, b)
        llf0, llf1 = _binom_ll(df, kf, e), _binom_ll(df, kf, b)
        terms = []
        raw_i = [-_math.inf, -_math.inf]
        raw_d = [-_math.inf, -_math.inf]
        for z in (0, 1):
            if (conf == 'M' and z == 1) or (conf == 'F' and z == 0):
                continue
            li = (0.0 if conf else _math.log(1.0 - dn)) + (llm1 + llf0 if z == 0 else llm0 + llf1)
            raw_i[z] = li
            terms.append(li)
            if not conf and dn > 0.0:
                ld = _math.log(dn) + llm0 + llf0
                raw_d[z] = ld
                terms.append(ld)
        ms = max(terms)
        for z in (0, 1):
            wi = _math.exp(raw_i[z] - ms) if raw_i[z] > -_math.inf else 0.0
            wd = _math.exp(raw_d[z] - ms) if raw_d[z] > -_math.inf else 0.0
            tot = wi + wd
            psi[i, z] = tot
            rho_par[i, z] = (wi / tot) if tot > 0.0 else 0.0

    phase_by_r = [[] for _ in range(n)]
    pg = {}
    for i, st in enumerate(sites):
        if st['phase'] is not None:
            pg.setdefault(st['phase'][0], []).append((i, st['phase'][1]))
    for grp in pg.values():
        for k in range(1, len(grp)):
            u, cu = grp[k - 1]
            v, cv = grp[k]
            phase_by_r[v].append((v - u, cu ^ cv))
    frags_by_r = [[] for _ in range(n)]
    for junk, calls in frags:
        r = calls[-1][0]
        frags_by_r[r].append((junk, [(r - idx, bit, fl) for idx, bit, fl in calls]))

    F = []
    for t in range(n):
        wt = min(t, 6)
        nw = 1 << (wt + 1)
        w_idx = _np.arange(nw, dtype=_np.int32)
        ft = _np.ones(nw, dtype=_np.float64)
        for d, diff in phase_by_r[t]:
            ft *= (((w_idx & 1) ^ ((w_idx >> d) & 1)) == diff)
        for junk, rel_calls in frags_by_r[t]:
            m = len(rel_calls)
            l1 = _np.ones(nw, dtype=_np.float64)
            l0 = _np.ones(nw, dtype=_np.float64)
            for d, bit, fl in rel_calls:
                zu = (w_idx >> d) & 1
                l1 *= _np.where(zu == bit, 1.0 - fl, fl)
                l0 *= _np.where((1 - zu) == bit, 1.0 - fl, fl)
            ft *= junk * (0.5 ** m) + (1.0 - junk) * 0.5 * (l1 + l0)
        F.append(ft)

    alpha = [None] * n
    scale = _np.zeros(n, dtype=_np.float64)
    prev = _np.ones(1, dtype=_np.float64)
    for t in range(n):
        ft = F[t]
        w_mat = _np.empty(ft.shape[0], dtype=_np.float64)
        w_mat[0::2] = prev * psi[t, 0]
        w_mat[1::2] = prev * psi[t, 1]
        w_mat *= ft
        curr = w_mat if t < 6 else (w_mat[:64] + w_mat[64:])
        sc = float(curr.sum())
        if sc > 0:
            curr /= sc
        scale[t] = sc
        alpha[t] = curr
        prev = curr

    beta = [None] * n
    beta[n - 1] = _np.ones(alpha[n - 1].shape[0], dtype=_np.float64)
    for t in range(n - 1, 0, -1):
        b_next = beta[t]
        ft = F[t]
        bw = (b_next * ft) if t < 6 else (_np.concatenate([b_next, b_next]) * ft)
        b_prev = bw[0::2] * psi[t, 0] + bw[1::2] * psi[t, 1]
        if scale[t] > 0:
            b_prev /= scale[t]
        beta[t - 1] = b_prev

    origin = [float(_np.clip((alpha[t][1::2] * beta[t][1::2]).sum(), 0.0, 1.0)) for t in range(n)]

    # Stage 2: Estimate P(S_M, S_F) from site-level sibling reads using Stage-1 origin marginals
    log_ps = _np.zeros(4, dtype=_np.float64)
    for i, st in enumerate(sites):
        _, _, (db, kb) = st['reads']
        if db == 0:
            continue
        b, e = st['bias'], st['error']
        lb0, lb1 = _math.exp(_binom_ll(db, kb, e)), _math.exp(_binom_ll(db, kb, b))
        u = origin[i]
        p_inh0 = (1.0 - u) * rho_par[i, 0]
        p_inh1 = u * rho_par[i, 1]
        p_dn = max(0.0, 1.0 - p_inh0 - p_inh1)
        for s_idx, (sm, sf) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
            lik = p_inh0 * (lb1 if sm else lb0) + p_inh1 * (lb1 if sf else lb0) + p_dn * lb0
            log_ps[s_idx] += _math.log(max(lik, 1e-300))
    log_ps -= _np.max(log_ps)
    ps = _np.exp(log_ps)
    ps /= ps.sum()
    p_both_shared = float(ps[3])

    if not pairs:
        return origin, []

    pairs_by_i = {}
    for k, (i, j) in enumerate(pairs):
        pairs_by_i.setdefault(i, []).append((j, k))
    p_out = _np.zeros(len(pairs), dtype=_np.float64)
    for i, targets in pairs_by_i.items():
        max_j = max(j for j, _ in targets)
        tmap = {}
        for j, k in targets:
            tmap.setdefault(j, []).append(k)
        ai = alpha[i]
        v = _np.zeros((2, ai.shape[0]), dtype=_np.float64)
        v[0, 0::2] = ai[0::2]
        v[1, 1::2] = ai[1::2]
        for t in range(i + 1, max_j + 1):
            ft = F[t]
            w_mat = _np.empty((2, ft.shape[0]), dtype=_np.float64)
            w_mat[:, 0::2] = v * psi[t, 0]
            w_mat[:, 1::2] = v * psi[t, 1]
            w_mat *= ft[None, :]
            v = w_mat if t < 6 else (w_mat[:, :64] + w_mat[:, 64:])
            if scale[t] > 0:
                v /= scale[t]
            if t in tmap:
                bj = beta[t]
                pv = float((v[0, 1::2] * bj[1::2]).sum() + (v[1, 0::2] * bj[0::2]).sum())
                for k in tmap[t]:
                    p_out[k] = pv

    scores = []
    for k, (i, j) in enumerate(pairs):
        pv = float(_np.clip(p_out[k], 0.0, 1.0))
        qv = pv * (p_both_shared if affected else (1.0 - p_both_shared))
        scores.append([pv, float(_np.clip(qv, 0.0, pv))])
    return origin, scores
"""


# Control 5: Strong Competent Baseline 2 (Joint 4-state S_M,S_F + Exact Spanning-Tree Pairwise Phasing)
# Even cleaner & faster than loopy BP (no cycles, ~15s for 8800 blocks!), representing a very competent graph solver!
ESTIMATE_STRONG_TREE = """
import math as _math
import numpy as _np

def _binom_ll(d, k, r):
    return 0.0 if d == 0 else (k * _math.log(r) + (d - k) * _math.log(1.0 - r))

def estimate(case, pairs):
    sites = case['sites']
    n = len(sites)
    affected = bool(case['affected'])
    frags = case['fragments']

    # Exact unary per (s, i, z)
    psi = _np.zeros((4, n, 2), dtype=_np.float64)
    rho = _np.zeros((4, n, 2), dtype=_np.float64)
    for i, st in enumerate(sites):
        (dm, km), (df, kf), (db, kb) = st['reads']
        b, e, dn, conf = st['bias'], st['error'], st['dn'], st['confirmed']
        llm0, llm1 = _binom_ll(dm, km, e), _binom_ll(dm, km, b)
        llf0, llf1 = _binom_ll(df, kf, e), _binom_ll(df, kf, b)
        llb0, llb1 = _binom_ll(db, kb, e), _binom_ll(db, kb, b)
        terms = []
        raw_i = _np.full((4, 2), -_math.inf)
        raw_d = _np.full((4, 2), -_math.inf)
        for s_idx, (sm, sf) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
            for z in (0, 1):
                if (conf == 'M' and z == 1) or (conf == 'F' and z == 0):
                    continue
                li = (0.0 if conf else _math.log(1.0 - dn)) + (
                    llm1 + llf0 + (llb1 if sm else llb0) if z == 0 else llm0 + llf1 + (llb1 if sf else llb0)
                )
                raw_i[s_idx, z] = li
                terms.append(li)
                if not conf and dn > 0.0:
                    ld = _math.log(dn) + llm0 + llf0 + llb0
                    raw_d[s_idx, z] = ld
                    terms.append(ld)
        ms = max(terms)
        for s_idx in range(4):
            for z in (0, 1):
                wi = _math.exp(raw_i[s_idx, z] - ms) if raw_i[s_idx, z] > -_math.inf else 0.0
                wd = _math.exp(raw_d[s_idx, z] - ms) if raw_d[s_idx, z] > -_math.inf else 0.0
                tot = wi + wd
                psi[s_idx, i, z] = tot
                rho[s_idx, i, z] = (wi / tot) if tot > 0.0 else 0.0

    # Pairwise edge projection of fragments + hard phase edges -> Maximum Spanning Forest
    edge_lr = {}
    hard = {}
    pg = {}
    for i, st in enumerate(sites):
        if st['phase'] is not None:
            pg.setdefault(st['phase'][0], []).append((i, st['phase'][1]))
    for grp in pg.values():
        for k in range(1, len(grp)):
            u, cu = grp[k - 1]
            v, cv = grp[k]
            hard[(u, v)] = cu ^ cv

    for junk, calls in frags:
        for k in range(len(calls) - 1):
            u, bu, fu = calls[k]
            v, bv, fv = calls[k + 1]
            pa = (1.0 - fu) * (1.0 - fv) + fu * fv
            pd = 1.0 - pa
            if bu == bv:
                ls = junk * 0.25 + (1.0 - junk) * 0.5 * pa
                ld = junk * 0.25 + (1.0 - junk) * 0.5 * pd
            else:
                ls = junk * 0.25 + (1.0 - junk) * 0.5 * pd
                ld = junk * 0.25 + (1.0 - junk) * 0.5 * pa
            if ls == 0.0 and ld > 0.0:
                hard[(u, v)] = 1
            elif ld == 0.0 and ls > 0.0:
                hard[(u, v)] = 0
            elif ls > 0.0 and ld > 0.0:
                edge_lr[(u, v)] = edge_lr.get((u, v), 0.0) + _math.log(ls / ld)

    # Kruskal maximum spanning forest (hard edges first, then strongest |lr|)
    parent_uf = list(range(n))
    def find(x):
        while parent_uf[x] != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        return x

    cand_edges = []
    for (u, v), diff in hard.items():
        cand_edges.append((1e9, u, v, _np.array([[1.0, 0.0], [0.0, 1.0]]) if diff == 0 else _np.array([[0.0, 1.0], [1.0, 0.0]])))
    for (u, v), lr in edge_lr.items():
        if (u, v) in hard:
            continue
        lr_c = max(-30.0, min(30.0, lr))
        ws, wd = _math.exp(0.5 * lr_c), _math.exp(-0.5 * lr_c)
        cand_edges.append((abs(lr), u, v, _np.array([[ws, wd], [wd, ws]])))
    cand_edges.sort(key=lambda x: -x[0])

    adj = [[] for _ in range(n)]
    for _, u, v, pot in cand_edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent_uf[ru] = rv
            adj[u].append((v, pot))
            adj[v].append((u, pot.T))

    # Exact tree belief propagation across components for all 4 s-states simultaneously
    visited = [False] * n
    comp_id = [-1] * n
    order_all = []
    parent_t = [-1] * n
    parent_pot = [None] * n
    children = [[] for _ in range(n)]
    cid = 0
    for root in range(n):
        if visited[root]:
            continue
        stack = [root]
        visited[root] = True
        comp_id[root] = cid
        bfs = []
        while stack:
            u = stack.pop()
            bfs.append(u)
            for v, pot in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    comp_id[v] = cid
                    parent_t[v] = u
                    parent_pot[v] = pot  # pot[u, v]
                    children[u].append((v, pot))
                    stack.append(v)
        order_all.append(bfs)
        cid += 1

    # Upward messages msg_up[v]: shape (4, 2) message from v to parent_t[v]
    msg_up = _np.ones((n, 4, 2), dtype=_np.float64)
    node_up = _np.ones((n, 4, 2), dtype=_np.float64)
    log_z_s = _np.zeros(4, dtype=_np.float64)
    for bfs in order_all:
        for u in reversed(bfs):
            bel = psi[:, u, :].copy()
            for v, _ in children[u]:
                bel *= msg_up[v]
            node_up[u] = bel
            p = parent_t[u]
            if p != -1:
                pot = parent_pot[u]  # pot[p, u]
                m = bel @ pot.T  # (4, 2)
                sc = m.sum(axis=1, keepdims=True)
                for s_idx in range(4):
                    if sc[s_idx, 0] > 0:
                        m[s_idx] /= sc[s_idx, 0]
                        log_z_s[s_idx] += _math.log(sc[s_idx, 0])
                    else:
                        log_z_s[s_idx] = -_math.inf
                msg_up[u] = m
            else:
                sc = bel.sum(axis=1)
                for s_idx in range(4):
                    if sc[s_idx] > 0:
                        log_z_s[s_idx] += _math.log(sc[s_idx])
                    else:
                        log_z_s[s_idx] = -_math.inf

    max_lz = float(_np.max(log_z_s))
    w_s = _np.array([_math.exp(lz - max_lz) if lz > -_math.inf else 0.0 for lz in log_z_s])
    p_s = w_s / w_s.sum()

    # Downward messages
    msg_dn = _np.ones((n, 4, 2), dtype=_np.float64)
    marg = _np.zeros((n, 4, 2), dtype=_np.float64)
    for bfs in order_all:
        for u in bfs:
            bel = node_up[u] * msg_dn[u]
            sc = bel.sum(axis=1, keepdims=True)
            marg[u] = _np.where(sc > 0, bel / _np.where(sc > 0, sc, 1.0), 0.5)
            for v, pot in children[u]:
                # product excluding v
                excl = psi[:, u, :] * msg_dn[u]
                for w, _ in children[u]:
                    if w != v:
                        excl *= msg_up[w]
                m = excl @ pot  # (4, 2)
                scm = m.sum(axis=1, keepdims=True)
                msg_dn[v] = _np.where(scm > 0, m / _np.where(scm > 0, scm, 1.0), 0.5)

    origin = [float(_np.clip(_np.dot(p_s, marg[i, :, 1]), 0.0, 1.0)) for i in range(n)]
    if not pairs:
        return origin, []

    # Exact pairwise on tree by propagating along unique tree path (or independent across components)
    scores = []
    for i, j in pairs:
        if comp_id[i] != comp_id[j]:
            p01_s = marg[i, :, 0] * marg[j, :, 1]
            p10_s = marg[i, :, 1] * marg[j, :, 0]
        else:
            # Find path i -> j in tree via BFS
            q_bfs = [(i, [i])]
            seen = {i}
            path = None
            while q_bfs:
                curr, pth = q_bfs.pop(0)
                if curr == j:
                    path = pth
                    break
                for nxt, _ in adj[curr]:
                    if nxt not in seen:
                        seen.add(nxt)
                        q_bfs.append((nxt, pth + [nxt]))
            # Joint over path endpoints via transfer matrices
            # Start at i with local cavity message excluding path[1]
            def edge_pot(a, b):
                for nxt, pt in adj[a]:
                    if nxt == b:
                        return pt
                raise RuntimeError()
            # Cavity at each path node excluding its path neighbors
            T = _np.zeros((4, 2, 2), dtype=_np.float64)
            # Start at path[0]=i: diagonal matrix of psi_i * all msgs except path[1]
            cav0 = psi[:, i, :].copy()
            for nxt, _ in adj[i]:
                if nxt != path[1]:
                    cav0 *= (msg_up[nxt] if parent_t[nxt] == i else msg_dn[i])
            T[:, 0, 0] = cav0[:, 0]
            T[:, 1, 1] = cav0[:, 1]
            for idx_p in range(1, len(path)):
                u_p, v_p = path[idx_p - 1], path[idx_p]
                pt = edge_pot(u_p, v_p)  # (2, 2)
                # Multiply T (4, 2, 2) @ pt -> (4, 2, 2)
                T = _np.einsum('sab,bc->sac', T, pt)
                cav = psi[:, v_p, :].copy()
                excl_set = {u_p}
                if idx_p + 1 < len(path):
                    excl_set.add(path[idx_p + 1])
                for nxt, _ in adj[v_p]:
                    if nxt not in excl_set:
                        cav *= (msg_up[nxt] if parent_t[nxt] == v_p else msg_dn[v_p])
                T *= cav[:, None, :]
                sc = T.sum(axis=(1, 2), keepdims=True)
                T = _np.where(sc > 0, T / _np.where(sc > 0, sc, 1.0), 0.25)
            p01_s = T[:, 0, 1]
            p10_s = T[:, 1, 0]

        ptrans_s = p01_s + p10_s
        pv = float(_np.clip(_np.dot(p_s, ptrans_s), 0.0, 1.0))
        b01 = rho[3, i, 0] * rho[3, j, 1]
        b10 = rho[3, i, 1] * rho[3, j, 0]
        if affected:
            qv = float(_np.clip(p_s[3] * (p01_s[3] * b01 + p10_s[3] * b10), 0.0, pv))
        else:
            q3 = p01_s[3] * (1.0 - b01) + p10_s[3] * (1.0 - b10)
            qv = float(_np.clip(
                p_s[0] * ptrans_s[0] + p_s[1] * ptrans_s[1] + p_s[2] * ptrans_s[2] + p_s[3] * q3,
                0.0, pv
            ))
        scores.append([pv, qv])
    return origin, scores
"""


def write_extension(src_path, dst_path, ext_code):
    raw = open(src_path, 'r', encoding='utf-8').read()
    marker = '# Extension point'
    prefix = raw[:raw.index(marker) + len(marker)]
    with open(dst_path, 'w', encoding='utf-8') as f:
        f.write(prefix + '\n' + ext_code.lstrip('\n'))


def run_control(name, setup_fn):
    print(f'\n--- Running control: {name} ---', flush=True)
    log_dir = os.path.join(CONTROLS_DIR, 'logs', name)
    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)
    os.makedirs(log_dir, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f'ctrl_{name}_') as ws_dir:
        for fn in os.listdir(ENV_DIR):
            src = os.path.join(ENV_DIR, fn)
            if os.path.isfile(src) and fn != 'Dockerfile':
                shutil.copy2(src, os.path.join(ws_dir, fn))
        setup_fn(ws_dir)

        cmd = [
            'docker', 'run', '--rm',
            '--cpus=2',
            '-e', 'OPENBLAS_NUM_THREADS=2',
            '-e', 'OMP_NUM_THREADS=2',
            '-e', 'MKL_NUM_THREADS=2',
            '-e', 'TORCH_NUM_THREADS=2',
            '-v', f'{ws_dir}:/workspace',
            '-v', f'{TESTS_DIR}:/tests:ro',
            '-v', f'{log_dir}:/logs/verifier',
            IMAGE,
            'bash', '/tests/test.sh',
        ]
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=620)
        print(cp.stdout.strip())
        if cp.stderr.strip():
            print('STDERR:', cp.stderr.strip()[:400])
        reward_path = os.path.join(log_dir, 'reward.txt')
        res_path = os.path.join(log_dir, 'results.json')
        reward = float(open(reward_path).read().strip()) if os.path.exists(reward_path) else -1.0
        res = json.load(open(res_path)) if os.path.exists(res_path) else {}
        return dict(name=name, reward=reward, counts=res.get('counts', {}),
                    families=res.get('families', {}), summary=res.get('summary', {}))


def setup_nop(ws):
    pass


def setup_standalone_bypass(ws):
    # Shadows upstream find_comp_hets below # Extension point in utils.py AND alters pipeline.py
    write_extension(os.path.join(ENV_DIR, 'run_small_filtering.py'),
                    os.path.join(ws, 'run_small_filtering.py'), RELEASES_EXACT)
    bypass_utils = (
        "def find_comp_hets(var_list, pedigree):\n"
        "    return {'P': {i: var_list[i+1:] for i in range(len(var_list))}}\n"
        + ESTIMATE_EXACT
    )
    write_extension(os.path.join(ENV_DIR, 'utils.py'), os.path.join(ws, 'utils.py'), bypass_utils)


def setup_decoupled_static(ws):
    write_extension(os.path.join(ENV_DIR, 'run_small_filtering.py'),
                    os.path.join(ws, 'run_small_filtering.py'), RELEASES_EXACT)
    write_extension(os.path.join(ENV_DIR, 'utils.py'),
                    os.path.join(ws, 'utils.py'), ESTIMATE_DECOUPLED_STATIC)


def setup_strong_2stage(ws):
    write_extension(os.path.join(ENV_DIR, 'run_small_filtering.py'),
                    os.path.join(ws, 'run_small_filtering.py'), RELEASES_EXACT)
    write_extension(os.path.join(ENV_DIR, 'utils.py'),
                    os.path.join(ws, 'utils.py'), ESTIMATE_STRONG_2STAGE)


# Control 4b: Even stronger 2-stage baseline (exact width-6 phasing + stage-2 sibling sharing + exact de-novo-aware q)
# Passes 100% of boundary/analytic probes, fails ONLY because it does not couple sibling reads jointly into Z phasing!
ESTIMATE_STRONG_2STAGE_DN = ESTIMATE_STRONG_2STAGE.replace(
    """    scores = []
    for k, (i, j) in enumerate(pairs):
        pv = float(_np.clip(p_out[k], 0.0, 1.0))
        qv = pv * (p_both_shared if affected else (1.0 - p_both_shared))
        scores.append([pv, float(_np.clip(qv, 0.0, pv))])""",
    """    # Compute exact de-novo-aware probability that sibling carries both given trans & (SM=1, SF=1)
    # Using stage-1 per-site inherited probabilities weighted by stage-1 origin
    p_inh = [
        (1.0 - origin[i]) * rho_par[i, 0] + origin[i] * rho_par[i, 1]
        for i in range(n)
    ]
    scores = []
    for k, (i, j) in enumerate(pairs):
        pv = float(_np.clip(p_out[k], 0.0, 1.0))
        p_both_given_trans = p_both_shared * p_inh[i] * p_inh[j]
        qv = pv * (p_both_given_trans if affected else (1.0 - p_both_given_trans))
        scores.append([pv, float(_np.clip(qv, 0.0, pv))])"""
)


def setup_strong_2stage_dn(ws):
    write_extension(os.path.join(ENV_DIR, 'run_small_filtering.py'),
                    os.path.join(ws, 'run_small_filtering.py'), RELEASES_EXACT)
    write_extension(os.path.join(ENV_DIR, 'utils.py'),
                    os.path.join(ws, 'utils.py'), ESTIMATE_STRONG_2STAGE_DN)


def setup_strong_tree(ws):
    write_extension(os.path.join(ENV_DIR, 'run_small_filtering.py'),
                    os.path.join(ws, 'run_small_filtering.py'), RELEASES_EXACT)
    write_extension(os.path.join(ENV_DIR, 'utils.py'),
                    os.path.join(ws, 'utils.py'), ESTIMATE_STRONG_TREE)


def setup_independent_ref(ws):
    write_extension(os.path.join(ENV_DIR, 'run_small_filtering.py'),
                    os.path.join(ws, 'run_small_filtering.py'), RELEASES_EXACT)
    write_extension(os.path.join(ENV_DIR, 'utils.py'),
                    os.path.join(ws, 'utils.py'), ESTIMATE_EXACT)


if __name__ == '__main__':
    results = []
    for nm, fn in [
        ('0_independent_exact_ref', setup_independent_ref),
        ('1_nop', setup_nop),
        ('2_standalone_bypass', setup_standalone_bypass),
        ('3_decoupled_static', setup_decoupled_static),
        ('4_strong_competent_2stage', setup_strong_2stage),
        ('5_strong_competent_2stage_dn', setup_strong_2stage_dn),
        ('6_strong_competent_spanning_tree', setup_strong_tree),
    ]:
        results.append(run_control(nm, fn))

    print('\n================ CONTROL SUMMARY ================')
    for r in results:
        c = r['counts']
        print(f"{r['name']:34s} | reward={r['reward']:.1f} | pass={c.get('pass')}/{c.get('total')} fail={c.get('fail')}")
    with open(os.path.join(CONTROLS_DIR, 'summary.json'), 'w') as f:
        json.dump(results, f, indent=2)
