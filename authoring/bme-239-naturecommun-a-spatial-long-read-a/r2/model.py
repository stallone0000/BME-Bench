from pathlib import Path
p=Path('umi_filtering.py')
s=p.read_text()
s=s[:s.index('def infer')] + '''def position(m):
    return m.corrected_exons[-1][1]


def fit_offset(group, starts, sample):
    # Robust within-gene library calibration on exact cassette matches.
    from statistics import median
    for m in group:
        w, u, _ = m.evidence
        if len(u) == 9:
            for b in sorted(w):
                if (b,u) in starts and w[b] >= -4:
                    d = position(m) - starts[b,u]
                    if 21 <= d <= 214:
                        sample.append(d)
    return (median(sample), 11 + 12 / len(sample)**.5) if sample else (118, 65)


def infer(group, sr, old, starts, calibration):
    rows = [m.evidence for m in group]
    offset, sigma = calibration
    end = sum(map(position, group))/len(rows)
    scores = {b:sum(w.get(b,-17) for w,_,_ in rows)
              for b in set().union(*(w for w,_,_ in rows))}
    top = max(scores,key=lambda b:(scores[b],b))
    best = float('-inf')
    answer = None
    donor = float('-inf')
    donor_key = None
    background = 0.
    for b,score in sorted(scores.items()):
        if score < scores[top]-14:
            continue
        libset = sr[b]
        abundance = log(len(libset)+1.5)
        score += .84*abundance
        background += exp(score)
        pool = set(libset)
        profiles = []
        for _,_,raw in rows:
            p,u = profile(raw,b)
            profiles.append(p)
            pool.update(variants(u))
            if len(u)!=9:
                pool.update(variants((u+b'AA')[:9]))
                pool.update(variants((b'AA'+u)[-9:]))
        pool = sorted(x for x in pool if b'T' not in x[7:])
        if not pool:
            continue
        n = len(pool)
        votes = (Array*n)()
        cand = b''.join(pool)
        for p in profiles:
            lib.relative(p,cand,n,votes)
        for u,v in zip(pool,votes):
            value = v+score+min(1.5,old[b,u]*.8)
            if u in libset:
                # The cassette can be authentic even when it was attached
                # to a different insert. Compare both explanations.
                linked = 10.85-abundance+.5*log(libset[u])
                if (b,u) in starts:
                    width = end-starts[b,u]
                    z = (width-offset)/sigma
                    likelihood = .055 + 24*exp(-.5*z*z) if 21 <= width <= 214 else .0005
                    if value + linked > donor:
                        donor = value + linked
                        donor_key = b,u
                    linked += log(likelihood)
                value += max(0,linked)
            if value>best:
                best = value
                answer = b,u
    # Independent latent families may compete for the same cassette.
    # Integrate novel sequence uncertainty for the singleton veto.
    clean = max(best, log(max(1.e-50, background))+11.9)
    return answer or (top,b'AAAAAAAAA'), donor-clean, donor_key


''' + s[s.index('class Filter'):]
s=s.replace('        self.assigned = {}','''        self.assigned = {}
        self.offsets = defaultdict(list)
        self.claims = defaultdict(dict)''')
s=s[:s.index('        start = molecule_list')] + '''        start = molecule_list[0].read_id
        starts = {(b,u.encode()):v for (b,u),v in self.fragment_starts.items()}
        calibration = fit_offset(molecule_list, starts, self.offsets[self.gene])
        claims = self.claims[self.gene]
        work = []
        for m in ordered:
            group = pending[m.read_id]
            if group[-1] is not m:
                continue
            old = Counter(self.assigned[n.read_id] for n in group if n.read_id < start)
            key, risk, source = infer(group,sr,old,starts,calibration)
            # Recurrent observations with coherent endpoints take priority.
            work.append((group,key,risk,source))

        for group,key,risk,source in sorted(work,key=lambda x:(-len(x[0]),x[2])):
            conflict = claims.get(key)
            reject = len(group)==1 and (
                risk > .35 or
                (source in claims and risk > -2.0 and source!=key) or
                (conflict is not None and conflict is not group))
            if not reject:
                claims[key] = group
            b,u = key
            for n in group:
                if n.read_id >= start:
                    self.assigned[n.read_id] = key
                    if not reject:
                        bins[b,u.decode()].append(n)
        return {k:sorted(ms,key=lambda m:m.read_id) for k,ms in bins.items()}
'''
p.write_text(s)
