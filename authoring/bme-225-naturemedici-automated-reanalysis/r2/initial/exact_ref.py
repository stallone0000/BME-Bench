"""Independent reference model & strict contract validator for BME-Bench verifier."""
from __future__ import annotations
import math
import itertools
from planning import plan
import numpy as np


CEILINGS = {
    'A': dict(origin=0.021793, spurious=0.029070, missed=0.029862, segregation=0.022912, review=0.077807, joint=0.149202),
    'B': dict(origin=0.050559, spurious=0.072592, missed=0.069111, segregation=0.046916, review=0.158416, joint=0.344468),
    'C': dict(origin=0.032311, spurious=0.044235, missed=0.042959, segregation=0.028609, review=0.094066, joint=0.205618),
    'D': dict(origin=0.035257, spurious=0.048044, missed=0.047205, segregation=0.033777, review=0.113015, joint=0.232369),
    'Pooled': dict(origin=0.035426, spurious=0.048420, missed=0.047248, segregation=0.033183, review=0.111275, joint=0.232752),
}


def ref_annotate(case: dict, rnd: dict) -> list[int]:
    gene = case['gene']
    crit = {'stop_gained', 'frameshift', 'splice_donor', 'splice_acceptor'}
    out = []
    for site, (status, stars) in zip(case['sites'], rnd['ratings'], strict=True):
        low = status.lower()
        patho = 'pathogenic' in low
        conf_benign = ('benign' in low) and (stars > 0)
        pop_ok = patho or ((site['af'] or 0.0) < 0.01)
        ac_raw = site.get('AC')
        af_raw = site.get('AF')
        ac = (ac_raw[0] if isinstance(ac_raw, (list, tuple)) else ac_raw) or 0
        af = (af_raw[0] if isinstance(af_raw, (list, tuple)) else af_raw) or 0.0
        ac_ok = patho or (ac <= 4 or af < 0.03)
        if conf_benign or not pop_ok or not ac_ok:
            out.append(0)
            continue
        csqs = [
            c for c in site['csq']
            if c['gene_id'] == gene
            and (c['biotype'] in ('protein_coding', 'snRNA') or 'NM' in c.get('mane_id', ''))
        ]
        high = int(any(crit & set(c['consequence'].split('&')) for c in csqs))
        supp = int(any((c.get('am_pathogenicity') or 0.0) >= 0.85 for c in csqs))
        plp = int(patho and stars > 0)
        out.append(supp | (high << 1) | (plp << 2))
    return out


def ref_candidates(case: dict) -> list[tuple[int, int]]:
    sites = case['sites']
    n = len(sites)
    out = []
    for i in range(n):
        pi = sites[i]['phase']
        ci = sites[i]['confirmed']
        for j in range(i + 1, n):
            pj = sites[j]['phase']
            cj = sites[j]['confirmed']
            if pi is not None and pj is not None and pi[0] == pj[0] and pi[1] == pj[1]:
                continue
            if ci and ci == cj:
                continue
            out.append((i, j))
    return out


def ref_releases(case: dict, marks: list[list[int]], partners: list[tuple[int, int]]) -> list[list[int]]:
    events = []
    hist: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    for t, rnd in enumerate(case['rounds']):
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


def ref_dispatch(
    case: dict,
    marks: list[list[int]],
    events: list[list[int]],
    pairs: list[tuple[int, int]],
    scores: list[list[float]],
) -> list[list[int]]:
    rounds = case['rounds']
    t = len(rounds) - 1
    rnd = rounds[t]
    slots = int(rnd['slots'])
    if slots <= 0 or not rnd['green']:
        return []

    used = set()
    for wave_orders in case['orders']:
        for i, j in wave_orders:
            used.add(i)
            used.add(j)

    pair_events: dict[tuple[int, int], list[int]] = {}
    for w, i, j in events:
        pair_events.setdefault((i, j), []).append(w)

    score_map = {tuple(p): sc for p, sc in zip(pairs, scores, strict=True)}
    mt = marks[t]

    elig = []
    for (i, j), ev_waves in sorted(pair_events.items()):
        if i in used or j in used:
            continue
        mi, mj = mt[i], mt[j]
        if mi <= 0 or mj <= 0 or ((mi | mj) & 6) == 0:
            continue
        ev_sorted = sorted(ev_waves)
        if ev_sorted[-1] < t - 2:
            continue
        k = len(ev_sorted) - 1
        while k > 0 and ev_sorted[k] - ev_sorted[k - 1] <= 2:
            k -= 1
        f = ev_sorted[k]
        q = float(score_map[(i, j)][1])
        b = (1 if (mi & 4) else 0) + (1 if (mj & 4) else 0)
        x = math.floor(1000.0 * q + 0.5)
        prio = (t - f + 1) * (1 + b) * (10000 + x * (1000 - x))
        elig.append((prio, [i, j]))

    if not elig:
        return []

    best_sum = 0
    best_list: list[list[int]] = []
    for p1, e1 in elig:
        cand = [e1]
        if p1 > best_sum or (p1 == best_sum and cand < best_list):
            best_sum = p1
            best_list = cand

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
                cand = [e1, e2]
                if s > best_sum or (s == best_sum and cand < best_list):
                    best_sum = s
                    best_list = cand
    return best_list


def _site_weights(case: dict) -> np.ndarray:
    sites = case['sites']
    n = len(sites)
    w = np.zeros((n, 4, 4), dtype=np.float64)
    for i, s in enumerate(sites):
        dn = float(s['dn'])
        conf = s['confirmed']
        if conf == 'M':
            priors = (1.0, 0.0, 0.0, 0.0)
        elif conf == 'F':
            priors = (0.0, 0.0, 1.0, 0.0)
        else:
            priors = (0.5 * (1.0 - dn), 0.5 * dn, 0.5 * (1.0 - dn), 0.5 * dn)

        b = float(s['bias'])
        e = float(s['error'])
        lb, l1b = math.log(b), math.log(1.0 - b)
        le, l1e = math.log(e), math.log(1.0 - e)
        (dm, km), (df, kf), (ds, ks) = s['reads']
        ll_mc = km * lb + (dm - km) * l1b if dm else 0.0
        ll_mr = km * le + (dm - km) * l1e if dm else 0.0
        ll_fc = kf * lb + (df - kf) * l1b if df else 0.0
        ll_fr = kf * le + (df - kf) * l1e if df else 0.0
        ll_sc = ks * lb + (ds - ks) * l1b if ds else 0.0
        ll_sr = ks * le + (ds - ks) * l1e if ds else 0.0

        log_mat = np.full((4, 4), -np.inf, dtype=np.float64)
        for g in range(4):
            sm = (g >> 1) & 1
            sf = g & 1
            for x in range(4):
                if priors[x] <= 0.0:
                    continue
                ll = math.log(priors[x])
                ll += ll_mc if x == 0 else ll_mr
                ll += ll_fc if x == 2 else ll_fr
                s_car = (x == 0 and sm == 1) or (x == 2 and sf == 1)
                ll += ll_sc if s_car else ll_sr
                log_mat[g, x] = ll
        mx = np.max(log_mat)
        if np.isfinite(mx):
            w[i] = np.exp(log_mat - mx)
    return w


def brute_force_estimate(case: dict, pairs: list[tuple[int, int]]) -> tuple[list[float], list[list[float]]]:
    """Exact posterior by brute-force enumeration over all 4 * 4^U states (U <= 6)."""
    sites = case['sites']
    n = len(sites)
    affected = bool(case['affected'])
    unconf = [i for i, s in enumerate(sites) if s['confirmed'] == '']
    u = len(unconf)
    if u > 6:
        raise ValueError(f"Too many unconfirmed sites ({u}) for brute-force exact check")

    w_site = _site_weights(case)
    phase_sets: dict[int, list[tuple[int, int]]] = {}
    for i, s in enumerate(sites):
        ph = s['phase']
        if ph is not None:
            phase_sets.setdefault(ph[0], []).append((i, ph[1]))
    phase_list = [m for m in phase_sets.values() if len(m) >= 2]

    num_assign = 4 ** u
    X = np.zeros((num_assign, n), dtype=np.int8)
    for i, s in enumerate(sites):
        if s['confirmed'] == 'M':
            X[:, i] = 0
        elif s['confirmed'] == 'F':
            X[:, i] = 2
    for bit_idx, site_i in enumerate(unconf):
        X[:, site_i] = (np.arange(num_assign) // (4 ** bit_idx)) % 4

    Z = X >> 1
    valid = np.ones(num_assign, dtype=bool)
    for members in phase_list:
        i0, side0 = members[0]
        ref_o = Z[:, i0] ^ side0
        for ii, side_i in members[1:]:
            valid &= ((Z[:, ii] ^ side_i) == ref_o)

    X = X[valid]
    Z = Z[valid]
    m_valid = X.shape[0]
    weights = np.full((4, m_valid), 0.25, dtype=np.float64)

    for i in range(n):
        xi = X[:, i]
        for g in range(4):
            weights[g] *= w_site[i, g, xi]
        mx = float(np.max(weights))
        if mx > 0.0:
            weights /= mx

    frag_mult = np.ones(m_valid, dtype=np.float64)
    for junk, calls in case['fragments']:
        junk = float(junk)
        p0 = np.ones(m_valid, dtype=np.float64)
        p1 = np.ones(m_valid, dtype=np.float64)
        for idx, bit, flip in calls:
            flip = float(flip)
            zc = Z[:, idx]
            p0 *= np.where((1 - zc) == bit, 1.0 - flip, flip)
            p1 *= np.where(zc == bit, 1.0 - flip, flip)
        frag_mult *= junk * (0.5 ** len(calls)) + (1.0 - junk) * 0.5 * (p0 + p1)
        mx = float(np.max(frag_mult))
        if mx > 0.0:
            frag_mult /= mx
    weights *= frag_mult[None, :]

    for sample, junk, calls in case['molecules']:
        junk = float(junk)
        junk_term = junk * (0.5 ** len(calls))
        for g in range(4):
            sm = (g >> 1) & 1
            sf = g & 1
            f0 = np.full(m_valid, 0.5, dtype=np.float64)
            f1 = np.full(m_valid, 0.5, dtype=np.float64)
            for c_idx, (idx, bit, flip, sw) in enumerate(calls):
                flip = float(flip)
                sw = float(sw)
                if c_idx > 0:
                    f0, f1 = f0 * (1.0 - sw) + f1 * sw, f0 * sw + f1 * (1.0 - sw)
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
                else:
                    a0 = ((xc == 0) & (sm == 1)).astype(np.int8)
                    a1 = ((xc == 2) & (sf == 1)).astype(np.int8)
                f0 *= np.where(a0 == bit, 1.0 - flip, flip)
                f1 *= np.where(a1 == bit, 1.0 - flip, flip)
            weights[g] *= junk_term + (1.0 - junk) * (f0 + f1)
        mx = float(np.max(weights))
        if mx > 0.0:
            weights /= mx

    if 'rack' in sites[0]:
        # For each enumerated pedigree, integrate out the six rack permutations.
        rack_mass = np.repeat(weights[:,:,None]/6,6,axis=2)
        for i,site in enumerate(sites):
            reset,qc,counts = site['rack']
            rack_mass = (1-reset)*rack_mass + reset*rack_mass.mean(axis=2,keepdims=True)
            b,e = site['bias'],site['error']
            for r,perm in enumerate(itertools.permutations(range(3))):
                rack_mass[:,:,r] *= qc[r]
                for lane,sample in enumerate(perm):
                    d,k = counts[lane]
                    for g in range(4):
                        mother = X[:,i]==0
                        father = X[:,i]==2
                        sib = (mother & bool(g&2)) | (father & bool(g&1))
                        rate = np.where([mother,father,sib][sample],b,e)
                        rack_mass[g,:,r] *= rate**k*(1-rate)**(d-k)
            rack_mass /= rack_mass.max()
        weights = rack_mass.sum(axis=2)
    total = float(np.sum(weights))
    if not math.isfinite(total) or total<=0:
        raise ValueError('empty reference support')
    weights /= total
    w_assign = np.sum(weights, axis=0)
    origin = [float(np.sum(w_assign * Z[:, i])) for i in range(n)]
    scores = []
    w_g3 = weights[3]
    for i, j in pairs:
        trans = (Z[:, i] != Z[:, j])
        p = float(np.sum(w_assign[trans]))
        both_sib = ((X[:, i] == 0) & (X[:, j] == 2)) | ((X[:, i] == 2) & (X[:, j] == 0))
        p_both = float(np.sum(w_g3[both_sib]))
        q = p_both if affected else (p - p_both)
        scores.append([p, q])
    focus=case.get('focus',[])
    code=sum((Z[:,i].astype(int)<<k for k,i in enumerate(focus)),np.zeros(len(Z),int))
    return origin, scores, np.bincount(code,weights=w_assign,minlength=1<<len(focus))


def _is_valid_prob(x) -> bool:
    if isinstance(x, bool):
        return False
    if not isinstance(x, (int, float)):
        return False
    xf = float(x)
    return math.isfinite(xf) and (0.0 <= xf <= 1.0)


def _is_strict_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def implied_confirmed_origins(case: dict) -> dict[int, float]:
    """Propagate direct M/F confirmations across phase sets to get exact verified origins."""
    sites = case['sites']
    fixed: dict[int, float] = {}
    phase_sets: dict[int, list[tuple[int, int]]] = {}
    for i, s in enumerate(sites):
        if s['confirmed'] == 'M':
            fixed[i] = 0.0
        elif s['confirmed'] == 'F':
            fixed[i] = 1.0
        if s['phase'] is not None:
            phase_sets.setdefault(s['phase'][0], []).append((i, s['phase'][1]))
    for members in phase_sets.values():
        orient = None
        for i, side in members:
            if i in fixed:
                orient = int(fixed[i]) ^ side
                break
        if orient is not None:
            for i, side in members:
                fixed[i] = float(side ^ orient)
    return fixed


def validate_case_output(
    case: dict,
    resp,
    check_exact_bf: bool = False,
) -> dict:
    """Validate one family response [events, origin, scores, orders].
    Returns dict with keys:
      format_ok, events_ok, consistency_ok, exact_ok, dispatch_ok,
      errors (list[str]), sanitized_orders, pairs, origin, scores
    """
    res = dict(
        format_ok=True, events_ok=True, consistency_ok=True,
        exact_ok=True, dispatch_ok=True, errors=[],
        sanitized_orders=[], pairs=[], origin=[], scores=[],
    )
    n = len(case['sites'])
    marks = [ref_annotate(case, r) for r in case['rounds']]
    partners = ref_candidates(case)
    exp_events = ref_releases(case, marks, partners)
    exp_pairs = sorted({(i, j) for _, i, j in exp_events})
    res['pairs'] = exp_pairs

    focus=case.get('focus',[])
    law=None
    if isinstance(resp,list) and len(resp)==5 and focus:
        law=resp[-1]
        resp=resp[:4]
    if not isinstance(resp, list) or len(resp) != 4:
        res['format_ok'] = False
        res['events_ok'] = False
        res['consistency_ok'] = False
        res['exact_ok'] = False
        res['dispatch_ok'] = False
        res['errors'].append("Response is not a 4-element list")
        return res

    events, origin, scores, orders = resp

    # Check events format and exact match
    if not isinstance(events, list) or any(
        not (isinstance(e, list) and len(e) == 3 and all(_is_strict_int(v) for v in e))
        for e in events
    ):
        res['format_ok'] = False
        res['events_ok'] = False
        res['errors'].append("Malformed events list")
    elif events != exp_events:
        res['events_ok'] = False
        res['errors'].append(f"Events mismatch: got {len(events)}, expected {len(exp_events)}")

    # Check origin format and range [0, 1] (no tolerance)
    if not isinstance(origin, list) or len(origin) != n or not all(_is_valid_prob(x) for x in origin):
        res['format_ok'] = False
        res['consistency_ok'] = False
        res['exact_ok'] = False
        res['dispatch_ok'] = False
        res['errors'].append("Invalid origin list or out-of-range/non-finite/bool value")
        return res
    origin_f = [float(x) for x in origin]
    res['origin'] = origin_f

    # Check scores format and range [0, 1] (no tolerance)
    sub_pairs = sorted({(e[1], e[2]) for e in events}) if res['format_ok'] else exp_pairs
    if (
        not isinstance(scores, list)
        or len(scores) != len(sub_pairs)
        or any(
            not (isinstance(sc, list) and len(sc) == 2 and _is_valid_prob(sc[0]) and _is_valid_prob(sc[1]))
            for sc in scores
        )
    ):
        res['format_ok'] = False
        res['consistency_ok'] = False
        res['exact_ok'] = False
        res['dispatch_ok'] = False
        res['errors'].append("Invalid scores list or out-of-range/non-finite/bool value")
        return res
    scores_f = [[float(sc[0]), float(sc[1])] for sc in scores]
    res['scores'] = scores_f

    # Consistency invariants (1e-7 absolute tolerance)
    tol = 1e-7
    fixed = implied_confirmed_origins(case)
    for i, val in fixed.items():
        if abs(origin_f[i] - val) > tol:
            res['consistency_ok'] = False
            res['errors'].append(f"Verified origin[{i}]={origin_f[i]} != {val}")
            break

    sites = case['sites']
    for (i, j), (p, q) in zip(sub_pairs, scores_f):
        u, v = origin_f[i], origin_f[j]
        lo = abs(u - v)
        hi = min(u + v, 2.0 - u - v)
        if p < lo - tol or p > hi + tol:
            res['consistency_ok'] = False
            res['errors'].append(f"Frechet violation at {(i,j)}: p={p}, u={u}, v={v}")
            break
        if q > p + tol:
            res['consistency_ok'] = False
            res['errors'].append(f"q > p violation at {(i,j)}: q={q}, p={p}")
            break
        pi, pj = sites[i]['phase'], sites[j]['phase']
        if pi is not None and pj is not None and pi[0] == pj[0] and pi[1] != pj[1]:
            if abs(p - 1.0) > tol:
                res['consistency_ok'] = False
                res['errors'].append(f"Opposite phase set p != 1 at {(i,j)}: p={p}")
                break

    if focus:
        if (not isinstance(law,list) or len(law)!=1<<len(focus)
                or not all(map(_is_valid_prob,law)) or abs(sum(law)-1)>tol):
            res.update(consistency_ok=False, exact_ok=False, dispatch_ok=False)
            res['errors'].append("Missing or invalid joint phase distribution")
            return res
        res['law']=law
        bits=np.arange(len(law))[:,None] >> np.arange(len(focus)) & 1
        marg=np.array(law)@bits
        trans=marg[:,None]+marg[None,:]-2*(bits.T*law)@bits
        mismatch=any(abs(marg[k]-origin_f[i])>tol for k,i in enumerate(focus))
        for (i,j),(p,q) in zip(sub_pairs,scores_f):
            if i in focus and j in focus and abs(trans[focus.index(i),focus.index(j)]-p)>tol:
                mismatch=True
        if mismatch:
            res['consistency_ok']=False
            res['errors'].append('Joint law inconsistent with marginals')

    # Exact brute-force check on <= 6 unconfirmed sites (1e-5 absolute tolerance)
    if check_exact_bf and res['events_ok']:
        bf_origin, bf_scores, bf_law = brute_force_estimate(case, exp_pairs)
        if focus and max(abs(bf_law-law))>1e-5:
            res['exact_ok']=False
            res['errors'].append('Wrong joint phase distribution')
        for i, (u_sub, u_ref) in enumerate(zip(origin_f, bf_origin)):
            if abs(u_sub - u_ref) > 1e-5:
                res['exact_ok'] = False
                res['errors'].append(f"Exact origin[{i}] err={abs(u_sub - u_ref):.3e} (got {u_sub}, ref {u_ref})")
                break
        if res['exact_ok']:
            for k, ((p_sub, q_sub), (p_ref, q_ref)) in enumerate(zip(scores_f, bf_scores)):
                if abs(p_sub - p_ref) > 1e-5 or abs(q_sub - q_ref) > 1e-5:
                    res['exact_ok'] = False
                    res['errors'].append(
                        f"Exact pair {exp_pairs[k]} err=({abs(p_sub-p_ref):.3e}, {abs(q_sub-q_ref):.3e})"
                    )
                    break

    # Dispatch check (evaluated against candidate's submitted events/pairs/scores)
    if not isinstance(orders, list) or any(
        not (isinstance(o, list) and len(o) == 2 and _is_strict_int(o[0]) and _is_strict_int(o[1]) and o[0] < o[1])
        for o in orders
    ):
        res['format_ok'] = False
        res['dispatch_ok'] = False
        res['errors'].append("Malformed orders list")
    else:
        exp_orders = None
        if res['events_ok']:
            exp_orders = (plan(case, marks, events, sub_pairs, scores_f, law) if focus else
                          ref_dispatch(case, marks, events, sub_pairs, scores_f))
        if exp_orders is not None:
            if orders != exp_orders:
                res['dispatch_ok'] = False
                res['errors'].append(f"Suboptimal/wrong orders: got {orders}, expected {exp_orders}")
            else:
                res['sanitized_orders'] = orders

    return res
