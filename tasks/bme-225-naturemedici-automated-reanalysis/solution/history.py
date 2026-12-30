def releases(case, marks, partners):
    seen = {}
    result = []
    for t, (round_, masks) in enumerate(zip(case['rounds'], marks)):
        if not round_['green']:
            continue
        strength = [r if m & 4 else 0 for m, (_, r) in zip(masks, round_['ratings'])]
        for i, j in partners:
            a, b = masks[i], masks[j]
            if not a or not b or (a | b) < 2:
                continue
            prev = seen.get((i, j), (0, 0, 0, 0))
            if a & ~prev[0] or b & ~prev[1] or strength[i] > prev[2] or strength[j] > prev[3]:
                result.append([t, i, j])
                seen[i, j] = (a | prev[0], b | prev[1], max(strength[i], prev[2]), max(strength[j], prev[3]))
    return result


def dispatch(case, marks, events, pairs, scores, law=None):
    t = len(marks) - 1
    r = case['rounds'][t]
    if not r['green'] or not r['slots']:
        return []
    used = {x for batch in case['orders'] for edge in batch for x in edge}
    tickets = {}
    for when, i, j in events:
        first, last = tickets.get((i, j), (when, when))
        tickets[i, j] = (first if when - last <= 2 else when, when)
    if law is not None:
        import ctypes as c
        from utils import _lib
        bits = {i: 1<<k for k,i in enumerate(case['focus'])}
        risk, masks, edges = [], [], []
        for (i,j), (_,q) in zip(pairs,scores):
            a,b = marks[-1][i], marks[-1][j]
            first,last = tickets[i,j]
            if i not in bits or j not in bits or last<t-2 or not a or not b or (a|b)<2:
                continue
            masks.append(bits[i]|bits[j])
            risk.append((1+t-first)*(1+bool(a&4)+bool(b&4))*(1+q))
            edges.append([i,j])
        n = len(edges)
        blocked = sum(bits.get(i,0) for i in used)
        k = _lib.choose(len(law), n, (c.c_int*n)(*masks), (c.c_double*n)(*risk),
                        c.c_double(r['flip']), blocked, (c.c_double*len(law))(*law), 3)
        return [edges[k]] if k>=0 else []
    eligible = []
    for (i, j), (p, q) in zip(pairs, scores):
        first, last = tickets[i, j]
        a, b = marks[-1][i], marks[-1][j]
        if i in used or j in used or last < t-2 or not a or not b or (a|b)<2:
            continue
        x = int(1000*q + 0.5)
        weight = (1 + t-first) * (1 + int(bool(a&4)) + int(bool(b&4)))
        eligible.append((weight * (10000+x*(1000-x)), [i,j]))
    best = (0, [])
    for k, (v, pair) in enumerate(eligible):
        best = min(best, (-v, [pair]))
        if r['slots'] == 2:
            for w, other in eligible[k+1:]:
                if pair[0] not in other and pair[1] not in other:
                    best = min(best, (-v-w, [pair,other]))
    return best[1]
