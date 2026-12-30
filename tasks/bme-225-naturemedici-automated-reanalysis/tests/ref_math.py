"""Independent exact reference implementations and contract validators from CONTRACT.md."""
from __future__ import annotations
import math
from typing import Any
import numpy as np

# Rack channel-to-sample permutation table in exact CONTRACT.md order:
# 0: MFS, 1: MSF, 2: FMS, 3: FSM, 4: SMF, 5: SFM (0=M, 1=F, 2=S)
RACK_PERMS = (
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
)

CEILINGS = {
    'A': dict(Origin=0.021784, Spurious=0.029638, Missed=0.030215, Segregation=0.023264, Review=0.077548, Joint=0.150105),
    'B': dict(Origin=0.050568, Spurious=0.070181, Missed=0.068072, Segregation=0.046423, Review=0.157049, Joint=0.340132),
    'C': dict(Origin=0.032119, Spurious=0.043552, Missed=0.043012, Segregation=0.029787, Review=0.097887, Joint=0.206866),
    'D': dict(Origin=0.035353, Spurious=0.048664, Missed=0.048144, Segregation=0.034410, Review=0.114389, Joint=0.235976),
    'Pooled': dict(Origin=0.035414, Spurious=0.047999, Missed=0.047308, Segregation=0.033457, Review=0.111667, Joint=0.233270),
}


def is_valid_prob_number(x: Any) -> bool:
    if isinstance(x, bool):
        return False
    if not isinstance(x, (int, float)):
        return False
    xf = float(x)
    return math.isfinite(xf) and (0.0 <= xf <= 1.0)


def is_strict_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def ref_partners(case: dict) -> list[tuple[int, int]]:
    sites = case['sites']
    n = len(sites)
    out = []
    for i in range(n):
        ci = sites[i]['confirmed']
        pi = sites[i]['phase']
        for j in range(i + 1, n):
            cj = sites[j]['confirmed']
            pj = sites[j]['phase']
            if ci and ci == cj:
                continue
            if pi is not None and pj is not None and pi[0] == pj[0] and pi[1] == pj[1]:
                continue
            out.append((i, j))
    return out


def ref_annotate_site(site: dict, gene: str, status: str, stars: int) -> int:
    s_low = status.lower()
    path = 'pathogenic' in s_low
    if 'benign' in s_low and stars > 0:
        return 0
    if not path:
        af = site['af'] or 0.0
        if af >= 0.01:
            return 0
        ac = site.get('AC')
        if isinstance(ac, (list, tuple)):
            ac = ac[0]
        ac = ac or 0
        caf = site.get('AF')
        if isinstance(caf, (list, tuple)):
            caf = caf[0]
        caf = caf or 0.0
        if not (ac <= 4 or caf < 0.03):
            return 0
    csqs = [
        c for c in site['csq']
        if c['gene_id'] == gene and (c['biotype'] in ('protein_coding', 'snRNA') or 'NM' in c.get('mane_id', ''))
    ]
    high = int(any({'stop_gained', 'frameshift', 'splice_donor', 'splice_acceptor'} & set(c['consequence'].split('&')) for c in csqs))
    supp = int(any((c.get('am_pathogenicity') or 0.0) >= 0.85 for c in csqs))
    plp = int(path and stars > 0)
    return supp | (high << 1) | (plp << 2)


def ref_marks(case: dict) -> list[list[int]]:
    gene = case['gene']
    return [
        [ref_annotate_site(st, gene, status, stars) for st, (status, stars) in zip(case['sites'], r['ratings'])]
        for r in case['rounds']
    ]


def ref_releases(case: dict, marks: list[list[int]], partners: list[tuple[int, int]]) -> list[list[int]]:
    hist: dict[tuple[int, int], list[int]] = {}
    events = []
    for t, rnd in enumerate(case['rounds']):
        if not rnd['green']:
            continue
        mt = marks[t]
        ratings = rnd['ratings']
        for i, j in partners:
            mi, mj = mt[i], mt[j]
            if mi > 0 and mj > 0 and ((mi & 6) or (mj & 6)):
                si = ratings[i][1] if (mi & 4) else 0
                sj = ratings[j][1] if (mj & 4) else 0
                h = hist.get((i, j))
                if h is None:
                    events.append([t, i, j])
                    hist[(i, j)] = [mi, mj, si, sj]
                else:
                    if (mi & ~h[0]) or (mj & ~h[1]) or (si > h[2]) or (sj > h[3]):
                        events.append([t, i, j])
                    h[0] |= mi
                    h[1] |= mj
                    if si > h[2]:
                        h[2] = si
                    if sj > h[3]:
                        h[3] = sj
    events.sort()
    return events


def _open_tickets(case: dict, marks: list[list[int]], events: list[list[int]], pairs: list[tuple[int, int]]) -> dict[tuple[int, int], int]:
    t = len(case['rounds']) - 1
    if not case['rounds'][t]['green']:
        return {}
    mt = marks[t]
    ev_by_pair: dict[tuple[int, int], list[int]] = {}
    for et, i, j in events:
        ev_by_pair.setdefault((i, j), []).append(et)
    out = {}
    for pair in pairs:
        i, j = pair
        mi, mj = mt[i], mt[j]
        if not (mi > 0 and mj > 0 and ((mi & 6) or (mj & 6))):
            continue
        ts = ev_by_pair.get(pair)
        if not ts or ts[-1] < t - 2:
            continue
        idx = len(ts) - 1
        while idx > 0 and (ts[idx] - ts[idx - 1]) <= 2:
            idx -= 1
        out[pair] = ts[idx]
    return out


def ref_dispatch_routine(
    case: dict,
    marks: list[list[int]],
    events: list[list[int]],
    pairs: list[tuple[int, int]],
    scores: list[list[float]],
) -> list[list[int]]:
    t = len(case['rounds']) - 1
    slots = int(case['rounds'][t]['slots'])
    if slots <= 0 or not case['rounds'][t]['green']:
        return []
    consumed = set()
    for prev_list in case['orders']:
        for a, b in prev_list:
            consumed.add(a)
            consumed.add(b)
    tickets = _open_tickets(case, marks, events, pairs)
    score_map = {p: sc for p, sc in zip(pairs, scores)}
    mt = marks[t]
    eligible = []
    for (i, j), f_e in sorted(tickets.items()):
        if i in consumed or j in consumed:
            continue
        q = float(score_map[(i, j)][1])
        b = (1 if (mt[i] & 4) else 0) + (1 if (mt[j] & 4) else 0)
        x = math.floor(1000.0 * q + 0.5)
        pri = (t - f_e + 1) * (1 + b) * (10000 + x * (1000 - x))
        eligible.append(([i, j], pri))

    best_score = 0
    best_list: list[list[int]] = []
    # Size 1
    for e1, p1 in eligible:
        cand = [e1]
        if p1 > best_score or (p1 == best_score and cand < best_list):
            best_score = p1
            best_list = cand
    # Size 2
    if slots >= 2:
        m = len(eligible)
        for a in range(m):
            e1, p1 = eligible[a]
            i1, j1 = e1
            for b in range(a + 1, m):
                e2, p2 = eligible[b]
                i2, j2 = e2
                if i1 == i2 or i1 == j2 or j1 == i2 or j1 == j2:
                    continue
                tot = p1 + p2
                cand = [e1, e2]
                if tot > best_score or (tot == best_score and cand < best_list):
                    best_score = tot
                    best_list = cand
    return best_list


def evaluate_focus_dispatch_values(
    case: dict,
    marks: list[list[int]],
    events: list[list[int]],
    pairs: list[tuple[int, int]],
    scores: list[list[float]],
    law: list[float],
) -> list[tuple[float, list[int]]]:
    """Return sorted [(expected_3stage_charge, [i, j])] for every free pair in E."""
    t = len(case['rounds']) - 1
    slots = int(case['rounds'][t]['slots'])
    if slots <= 0 or not case['rounds'][t]['green']:
        return []
    focus = case['focus']
    fset = {s: k for k, s in enumerate(focus)}
    K = len(focus)
    mt = marks[t]
    tickets = _open_tickets(case, marks, events, pairs)
    score_map = {p: sc for p, sc in zip(pairs, scores)}

    consumed_init = 0
    for prev_list in case['orders']:
        for a, b in prev_list:
            if a in fset:
                consumed_init |= (1 << fset[a])
            if b in fset:
                consumed_init |= (1 << fset[b])

    E_pairs = []
    E_bitmasks = []
    E_weights = []
    E_tmasks = []
    n_h = 1 << K
    for (i, j), f_e in sorted(tickets.items()):
        if i in fset and j in fset:
            ki, kj = fset[i], fset[j]
            b_e = (1 if (mt[i] & 4) else 0) + (1 if (mt[j] & 4) else 0)
            q_e = float(score_map[(i, j)][1])
            w_e = float((t - f_e + 1) * (1 + b_e)) * (1.0 + q_e)
            tm = [1.0 if (((h >> ki) & 1) != ((h >> kj) & 1)) else 0.0 for h in range(n_h)]
            E_pairs.append([i, j])
            E_bitmasks.append((1 << ki) | (1 << kj))
            E_weights.append(w_e)
            E_tmasks.append(tm)

    free_first = [idx for idx, bm in enumerate(E_bitmasks) if (bm & consumed_init) == 0]
    if not free_first:
        return []

    s_law = sum(float(v) for v in law)
    if s_law <= 0.0:
        return []
    p0 = np.asarray(law, dtype=np.float64) / s_law
    flip = float(case['rounds'][t]['flip'])
    omf = 1.0 - flip
    nE = len(E_pairs)

    weights = np.asarray(E_weights, dtype=np.float64)
    tmasks = np.asarray(E_tmasks, dtype=np.float64)  # (nE, n_h)
    lik1 = np.where(tmasks > 0.5, omf, flip)         # (nE, n_h)
    lik0 = np.where(tmasks > 0.5, flip, omf)         # (nE, n_h)

    def charge(pi: np.ndarray) -> float:
        ps = tmasks @ pi
        return float(np.dot(weights, np.minimum(3.0 * (1.0 - ps), 2.0 * ps)))

    def solve_stage(pi: np.ndarray, consumed: int, stages_left: int) -> float:
        avail = [idx for idx in range(nE) if (E_bitmasks[idx] & consumed) == 0]
        if not avail:
            return float(stages_left) * charge(pi)
        best = math.inf
        for idx in avail:
            nc = consumed | E_bitmasks[idx]
            val = 0.0
            w1 = pi * lik1[idx]
            pr1 = float(w1.sum())
            if pr1 > 0.0:
                pi1 = w1 * (1.0 / pr1)
                val += pr1 * (charge(pi1) + (solve_stage(pi1, nc, stages_left - 1) if stages_left > 1 else 0.0))
            w0 = pi * lik0[idx]
            pr0 = float(w0.sum())
            if pr0 > 0.0:
                pi0 = w0 * (1.0 / pr0)
                val += pr0 * (charge(pi0) + (solve_stage(pi0, nc, stages_left - 1) if stages_left > 1 else 0.0))
            if val < best:
                best = val
        return best

    out = []
    for idx in free_first:
        nc = consumed_init | E_bitmasks[idx]
        val = 0.0
        w1 = p0 * lik1[idx]
        pr1 = float(w1.sum())
        if pr1 > 0.0:
            pi1 = w1 * (1.0 / pr1)
            val += pr1 * (charge(pi1) + solve_stage(pi1, nc, 2))
        w0 = p0 * lik0[idx]
        pr0 = float(w0.sum())
        if pr0 > 0.0:
            pi0 = w0 * (1.0 / pr0)
            val += pr0 * (charge(pi0) + solve_stage(pi0, nc, 2))
        out.append((val, E_pairs[idx]))
    return out


def check_dispatch_optimality(
    case: dict,
    marks: list[list[int]],
    events: list[list[int]],
    pairs: list[tuple[int, int]],
    scores: list[list[float]],
    orders: Any,
    law: list[float] | None = None,
) -> tuple[bool, str]:
    # Format check on orders
    if not isinstance(orders, list):
        return False, "orders is not a list"
    prev_item = None
    for item in orders:
        if not (isinstance(item, list) and len(item) == 2 and is_strict_int(item[0]) and is_strict_int(item[1])):
            return False, f"invalid order entry {item!r}"
        if not (0 <= item[0] < item[1] < len(case['sites'])):
            return False, f"order indices out of bounds {item!r}"
        if prev_item is not None and not (prev_item < item):
            return False, f"orders not strictly lexicographically sorted: {orders!r}"
        prev_item = item

    has_focus = ('focus' in case and case['focus'] is not None)
    if not has_focus:
        expected = ref_dispatch_routine(case, marks, events, pairs, scores)
        if orders != expected:
            return False, f"routine dispatch mismatch: got={orders!r}, expected={expected!r}"
        return True, "ok"

    # Focus 3-stage contingent check
    vals = evaluate_focus_dispatch_values(case, marks, events, pairs, scores, law)
    if not vals:
        if orders != []:
            return False, f"focus dispatch expected [] (no slot/free pair), got={orders!r}"
        return True, "ok"
    if len(orders) != 1:
        return False, f"focus dispatch expected singleton list, got={orders!r}"
    cand = orders[0]
    val_map = {tuple(p): v for v, p in vals}
    if tuple(cand) not in val_map:
        return False, f"focus dispatch chose ineligible/consumed pair {cand!r}"
    min_v = min(v for v, _ in vals)
    cand_v = val_map[tuple(cand)]
    # Fair floating-point guard (1e-11) around the exact 1e-8 contract tie threshold
    if cand_v > min_v + 1e-8 + 1e-11:
        best_p = min(p for v, p in vals if v <= min_v + 1e-8)
        return False, f"focus dispatch suboptimal: got={cand} (v={cand_v:.9f}), min_v={min_v:.9f}, best={best_p}"
    # Check lexicographic minimality among pairs clearly within 1e-8 of min_v
    for v, p in vals:
        if v <= min_v + 1e-8 - 1e-11 and p < cand:
            return False, f"focus dispatch tie-break violation: got={cand} (v={cand_v:.9f}), smaller pair {p} has v={v:.9f} <= min_v+1e-8"
    return True, "ok"


def check_response_format_and_consistency(
    case: dict,
    resp: Any,
    expected_events: list[list[int]],
    expected_pairs: list[tuple[int, int]],
) -> tuple[bool, str]:
    has_focus = ('focus' in case and case['focus'] is not None)
    exp_len = 5 if has_focus else 4
    if not isinstance(resp, list) or len(resp) != exp_len:
        return False, f"expected response list of length {exp_len}, got {type(resp).__name__} len={len(resp) if isinstance(resp, list) else 'N/A'}"

    events, origin, scores, orders = resp[0], resp[1], resp[2], resp[3]
    law = resp[4] if has_focus else None

    # Validate events exact match and integer types
    if not isinstance(events, list):
        return False, "events is not a list"
    for ev in events:
        if not (isinstance(ev, list) and len(ev) == 3 and all(is_strict_int(x) for x in ev)):
            return False, f"malformed event {ev!r}"
    if events != expected_events:
        return False, f"events mismatch: got {len(events)} events, expected {len(expected_events)}"

    n = len(case['sites'])
    if not isinstance(origin, list) or len(origin) != n:
        return False, f"origin length mismatch: got {len(origin) if isinstance(origin, list) else 'N/A'}, expected {n}"
    for idx, u in enumerate(origin):
        if not is_valid_prob_number(u):
            return False, f"invalid origin[{idx}]={u!r}"

    if not isinstance(scores, list) or len(scores) != len(expected_pairs):
        return False, f"scores length mismatch: got {len(scores) if isinstance(scores, list) else 'N/A'}, expected {len(expected_pairs)}"
    for k, sc in enumerate(scores):
        if not (isinstance(sc, list) and len(sc) == 2 and is_valid_prob_number(sc[0]) and is_valid_prob_number(sc[1])):
            return False, f"invalid scores[{k}]={sc!r}"

    tol = 1e-7
    # Propagate confirmed origins across phase sets
    sites = case['sites']
    phase_groups: dict[int, list[tuple[int, int]]] = {}
    for i, st in enumerate(sites):
        if st['phase'] is not None:
            phase_groups.setdefault(int(st['phase'][0]), []).append((i, int(st['phase'][1])))

    verified_origin: dict[int, float] = {}
    for i, st in enumerate(sites):
        if st['confirmed'] == 'M':
            verified_origin[i] = 0.0
        elif st['confirmed'] == 'F':
            verified_origin[i] = 1.0
    for members in phase_groups.values():
        orient = None
        for mi, ms in members:
            if mi in verified_origin:
                orient = int(verified_origin[mi]) ^ ms
                break
        if orient is not None:
            for mi, ms in members:
                verified_origin[mi] = float(ms ^ orient)

    for i, req in verified_origin.items():
        if abs(float(origin[i]) - req) > tol:
            return False, f"verified origin[{i}]={origin[i]} != {req}"

    pair_to_p = {}
    for (i, j), (p, q) in zip(expected_pairs, scores):
        u, v = float(origin[i]), float(origin[j])
        pf, qf = float(p), float(q)
        pair_to_p[(i, j)] = pf
        lo = abs(u - v)
        hi = min(u + v, 2.0 - u - v)
        if pf < lo - tol or pf > hi + tol:
            return False, f"Frechet violation pair ({i},{j}): p={pf}, u={u}, v={v}, bounds=[{lo},{hi}]"
        if qf > pf + tol:
            return False, f"q > p violation pair ({i},{j}): q={qf}, p={pf}"
        pi, pj = sites[i]['phase'], sites[j]['phase']
        if pi is not None and pj is not None and pi[0] == pj[0] and pi[1] != pj[1]:
            if abs(pf - 1.0) > tol:
                return False, f"verified opposite-phase pair ({i},{j}) has p={pf} != 1.0"

    if has_focus:
        focus = case['focus']
        K = len(focus)
        exp_law_len = 1 << K
        if not isinstance(law, list) or len(law) != exp_law_len:
            return False, f"law length mismatch: got {len(law) if isinstance(law, list) else 'N/A'}, expected {exp_law_len}"
        for h, lv in enumerate(law):
            if not is_valid_prob_number(lv):
                return False, f"invalid law[{h}]={lv!r}"
        s_law = sum(float(v) for v in law)
        if abs(s_law - 1.0) > tol:
            return False, f"law sum={s_law} != 1.0"
        for k, fi in enumerate(focus):
            marg = sum(float(law[h]) for h in range(exp_law_len) if (h >> k) & 1)
            if abs(marg - float(origin[fi])) > tol:
                return False, f"law marginal[{k}] (site {fi})={marg} != origin={origin[fi]}"
        for a in range(K):
            for b in range(a + 1, K):
                pair = (focus[a], focus[b])
                if pair in pair_to_p:
                    p_law = sum(float(law[h]) for h in range(exp_law_len) if ((h >> a) & 1) != ((h >> b) & 1))
                    if abs(p_law - pair_to_p[pair]) > tol:
                        return False, f"law opposite marginal {pair}={p_law} != p={pair_to_p[pair]}"

    return True, "ok"


def _logsumexp(arr: list[float]) -> float:
    m = max(arr)
    if m == -math.inf:
        return -math.inf
    return m + math.log(sum(math.exp(x - m) for x in arr))


def brute_force_estimate(case: dict, pairs: list[tuple[int, int]]):
    """Exact enumerative Bayesian posterior for blocks with <= 6 unconfirmed sites."""
    sites = case['sites']
    n = len(sites)
    has_rack = ('rack' in sites[0]) and (sites[0]['rack'] is not None)
    affected = bool(case['affected'])
    fragments = case.get('fragments', [])
    molecules = case.get('molecules', [])
    has_focus = ('focus' in case and case['focus'] is not None)
    focus = list(case['focus']) if has_focus else []

    unconf = [i for i, st in enumerate(sites) if st['confirmed'] == '']
    if len(unconf) > 6:
        raise ValueError(f"brute_force_estimate requires <= 6 unconfirmed sites, got {len(unconf)}")

    phase_groups: dict[int, list[tuple[int, int]]] = {}
    for i, st in enumerate(sites):
        ph = st['phase']
        if ph is not None:
            phase_groups.setdefault(int(ph[0]), []).append((i, int(ph[1])))

    fixed_z = [0 if st['confirmed'] == 'M' else (1 if st['confirmed'] == 'F' else -1) for st in sites]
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

    frag_ll_by_z = {}
    for z in valid_z_list:
        ll = 0.0
        for junk, calls in fragments:
            L = len(calls)
            p0 = 1.0
            p1 = 1.0
            for idx, bit, flip in calls:
                zi = z[idx]
                p0 *= (1.0 - flip) if bit == (1 - zi) else flip
                p1 *= (1.0 - flip) if bit == zi else flip
            prob = junk * (0.5 ** L) + 0.5 * (1.0 - junk) * (p0 + p1)
            if prob <= 0.0:
                ll = -math.inf
                break
            ll += math.log(prob)
        frag_ll_by_z[z] = ll

    def mol_loglik(mol, z, d, sm, sf) -> float:
        sample, junk, calls = mol
        L = len(calls)
        a0, a1 = 0.5, 0.5
        for c_idx, (idx, bit, flip, sw) in enumerate(calls):
            if c_idx > 0:
                a0, a1 = a0 * (1.0 - sw) + a1 * sw, a1 * (1.0 - sw) + a0 * sw
            zi, di = z[idx], d[idx]
            if sample == 'P':
                alt0, alt1 = 1 - zi, zi
            elif sample == 'M':
                alt0 = 1 if (zi == 0 and di == 0) else 0
                alt1 = 0
            elif sample == 'F':
                alt0 = 1 if (zi == 1 and di == 0) else 0
                alt1 = 0
            else:
                alt0 = 1 if (zi == 0 and di == 0 and sm == 1) else 0
                alt1 = 1 if (zi == 1 and di == 0 and sf == 1) else 0
            a0 *= (1.0 - flip) if bit == alt0 else flip
            a1 *= (1.0 - flip) if bit == alt1 else flip
        prob = junk * (0.5 ** L) + (1.0 - junk) * (a0 + a1)
        return math.log(prob) if prob > 0.0 else -math.inf

    def rack_loglik(z, d, sm, sf) -> float:
        if not has_rack:
            return 0.0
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
            bias, err = st['bias'], st['error']
            log_em = []
            for a in range(6):
                le = math.log(qc[a])
                for m in range(3):
                    dm, km = channels[m]
                    if dm > 0:
                        r = bias if carr[RACK_PERMS[a][m]] else err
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

    dn_sites = [i for i in unconf if sites[i]['dn'] > 0.0]
    states = []
    log_weights = []
    zero_d = tuple([0] * n)

    for z in valid_z_list:
        f_ll = frag_ll_by_z[z]
        if f_ll == -math.inf:
            continue
        p_mol_ll = 0.0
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

            mf_read_ll = 0.0
            for i, st in enumerate(sites):
                bias, err = st['bias'], st['error']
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
                    states.append((sm, sf, z, d_tup))
                    log_weights.append(log_prior_d + f_ll + p_mol_ll + mf_mol_ll + s_mol_ll + mf_read_ll + s_read_ll + r_ll)

    if not log_weights:
        raise ValueError("Zero probability model input")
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
                if sib_both if affected else (not sib_both):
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
