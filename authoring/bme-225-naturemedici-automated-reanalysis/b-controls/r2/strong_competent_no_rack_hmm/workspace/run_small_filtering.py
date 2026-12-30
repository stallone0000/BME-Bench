"""Static consequence and release filters. See LICENSE."""
from typing import Any

BENIGN = 'benign'
PATHOGENIC = 'Pathogenic'

def is_pathogenic(significance: str) -> bool:
    return PATHOGENIC.lower() in significance.lower()

def first_value(value: Any) -> Any:
    return value[0] if isinstance(value, tuple | list) else value

def is_confident_benign(significance: str, stars: int) -> bool:
    return BENIGN in significance.lower() and stars > 0

def clinvar_category_flags(significance: str, stars: int, gene_ids: set[str], new_genes: set[str]) -> dict[str, int]:
    pathogenic = is_pathogenic(significance)
    return {
        'pathogenic_flag': int(pathogenic),
        'categorybooleanclinvarplp': int(pathogenic and stars > 0),
        'categorybooleanclinvar0star': int(pathogenic and stars == 0),
        'categorybooleanclinvar0starnewgene': int(pathogenic and stars == 0 and bool(gene_ids & new_genes)),
    }

def passes_population_rare(gnomad_af: float | None, pathogenic_flag: int, af_threshold: float) -> bool:
    return bool(pathogenic_flag) or (gnomad_af or 0.0) < af_threshold

def passes_ac_filter(
    info: Any,
    pathogenic_flag: int,
    af_threshold: float,
    min_ac_to_filter: int,
) -> bool:
    if pathogenic_flag:
        return True
    ac = first_value(info.get('AC')) or 0
    af = first_value(info.get('AF')) or 0.0
    return ac <= min_ac_to_filter or af < af_threshold

def consequences_for_gene(consequences: list[dict], gene_id: str) -> list[dict]:
    return [
        csq
        for csq in consequences
        if csq['gene_id'] == gene_id
        and (csq['biotype'] in ('protein_coding', 'snRNA') or 'NM' in csq.get('mane_id', ''))
    ]

def category_alphamissense(consequences: list[dict], am_threshold: float) -> int:
    return int(any((csq.get('am_pathogenicity') or 0.0) >= am_threshold for csq in consequences))

def category_high_impact(consequences: list[dict], critical_csqs: set[str]) -> int:
    return int(any(critical_csqs & set(csq['consequence'].split('&')) for csq in consequences))


def annotate(case, release):
    gene = case['gene']
    labels = []
    for site, (status, stars) in zip(case['sites'], release['ratings'], strict=True):
        csq = consequences_for_gene(site['csq'], gene)
        flags = clinvar_category_flags(status, stars, {gene}, set())
        override = flags['pathogenic_flag']
        if (is_confident_benign(status, stars)
                or not passes_population_rare(site['af'], override, 0.01)
                or not passes_ac_filter(site, override, 0.03, 4)):
            labels.append(0)
            continue
        high = category_high_impact(csq, {'stop_gained', 'frameshift', 'splice_donor', 'splice_acceptor'})
        support = category_alphamissense(csq, 0.85)
        labels.append(support | high << 1 | flags['categorybooleanclinvarplp'] << 2)
    return labels


# Extension point

import math as _m

def releases(case, marks, partners):
    hist = {}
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

def _open_tickets(case, marks, events, pairs):
    t = len(case['rounds']) - 1
    if not case['rounds'][t]['green']:
        return {}
    mt = marks[t]
    ev_by_pair = {}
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

def _dispatch_routine(case, marks, events, pairs, scores):
    t = len(case['rounds']) - 1
    slots = int(case['rounds'][t]['slots'])
    if slots <= 0 or not case['rounds'][t]['green']:
        return []
    consumed = set()
    for prev in case['orders']:
        for a, b in prev:
            consumed.add(a); consumed.add(b)
    tickets = _open_tickets(case, marks, events, pairs)
    score_map = {p: sc for p, sc in zip(pairs, scores)}
    mt = marks[t]
    eligible = []
    for (i, j), f_e in sorted(tickets.items()):
        if i in consumed or j in consumed:
            continue
        q = float(score_map[(i, j)][1])
        b = (1 if (mt[i] & 4) else 0) + (1 if (mt[j] & 4) else 0)
        x = _m.floor(1000.0 * q + 0.5)
        pri = (t - f_e + 1) * (1 + b) * (10000 + x * (1000 - x))
        eligible.append(([i, j], pri))
    best_s = 0; best_l = []
    for e1, p1 in eligible:
        if p1 > best_s or (p1 == best_s and [e1] < best_l):
            best_s = p1; best_l = [e1]
    if slots >= 2:
        for a in range(len(eligible)):
            e1, p1 = eligible[a]
            for b in range(a + 1, len(eligible)):
                e2, p2 = eligible[b]
                if e1[0] in e2 or e1[1] in e2:
                    continue
                tot = p1 + p2
                if tot > best_s or (tot == best_s and [e1, e2] < best_l):
                    best_s = tot; best_l = [e1, e2]
    return best_l

def _dispatch_focus_stages(case, marks, events, pairs, scores, law, max_stages=3):
    t = len(case['rounds']) - 1
    slots = int(case['rounds'][t]['slots'])
    if slots <= 0 or not case['rounds'][t]['green']:
        return []
    focus = case['focus']
    fset = {s: k for k, s in enumerate(focus)}
    K = len(focus)
    n_h = 1 << K
    mt = marks[t]
    tickets = _open_tickets(case, marks, events, pairs)
    score_map = {p: sc for p, sc in zip(pairs, scores)}
    consumed_init = 0
    for prev in case['orders']:
        for a, b in prev:
            if a in fset: consumed_init |= (1 << fset[a])
            if b in fset: consumed_init |= (1 << fset[b])
    E_pairs, E_bm, E_w, E_tm = [], [], [], []
    for (i, j), f_e in sorted(tickets.items()):
        if i in fset and j in fset:
            ki, kj = fset[i], fset[j]
            b_e = (1 if (mt[i] & 4) else 0) + (1 if (mt[j] & 4) else 0)
            q_e = float(score_map[(i, j)][1])
            E_pairs.append([i, j])
            E_bm.append((1 << ki) | (1 << kj))
            E_w.append(float((t - f_e + 1) * (1 + b_e)) * (1.0 + q_e))
            E_tm.append([1.0 if (((h >> ki) & 1) != ((h >> kj) & 1)) else 0.0 for h in range(n_h)])
    free_first = [idx for idx, bm in enumerate(E_bm) if (bm & consumed_init) == 0]
    if not free_first:
        return []
    s_law = sum(law)
    p0 = [v / s_law for v in law]
    fl = float(case['rounds'][t]['flip'])
    omf = 1.0 - fl
    nE = len(E_pairs)
    lik1 = [[omf if E_tm[idx][h] > 0.5 else fl for h in range(n_h)] for idx in range(nE)]
    lik0 = [[fl if E_tm[idx][h] > 0.5 else omf for h in range(n_h)] for idx in range(nE)]
    def charge(pi):
        tot = 0.0
        for idx in range(nE):
            tm = E_tm[idx]
            pe = sum(pi[h] for h in range(n_h) if tm[h] > 0.5)
            tot += E_w[idx] * min(3.0 * (1.0 - pe), 2.0 * pe)
        return tot
    def rec(pi, cons, rem):
        avail = [idx for idx in range(nE) if (E_bm[idx] & cons) == 0]
        if not avail:
            return float(rem) * charge(pi)
        best = _m.inf
        for idx in avail:
            nc = cons | E_bm[idx]
            val = 0.0
            for lk in (lik1[idx], lik0[idx]):
                w = [pi[h] * lk[h] for h in range(n_h)]
                pr = sum(w)
                if pr > 0.0:
                    inv = 1.0 / pr
                    pi_n = [v * inv for v in w]
                    val += pr * (charge(pi_n) + (rec(pi_n, nc, rem - 1) if rem > 1 else 0.0))
            if val < best:
                best = val
        return best
    vals = []
    for idx in free_first:
        nc = consumed_init | E_bm[idx]
        val = 0.0
        for lk in (lik1[idx], lik0[idx]):
            w = [p0[h] * lk[h] for h in range(n_h)]
            pr = sum(w)
            if pr > 0.0:
                inv = 1.0 / pr
                pi_n = [v * inv for v in w]
                val += pr * (charge(pi_n) + (rec(pi_n, nc, max_stages - 1) if max_stages > 1 else 0.0))
        vals.append((val, E_pairs[idx]))
    mv = min(v for v, _ in vals)
    best_p = min(p for v, p in vals if v <= mv + 1e-8)
    return [best_p]

def dispatch(case, marks, events, pairs, scores, law=None):
    if 'focus' in case and case['focus'] is not None:
        return _dispatch_focus_stages(case, marks, events, pairs, scores, law, max_stages=3)
    return _dispatch_routine(case, marks, events, pairs, scores)
