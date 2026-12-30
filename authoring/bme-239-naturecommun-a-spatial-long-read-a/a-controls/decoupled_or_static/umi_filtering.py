"""Online linkage of mapped fragments and split-library observations."""
from collections import defaultdict, Counter
from math import exp, log
from families import UMIFilter
from caller import lib, Array, profile


def variants(u):
    if len(u) == 9:
        yield u
        for i in range(9):
            for x in b'ACGT':
                yield u[:i]+bytes([x])+u[i+1:]
    elif len(u) == 8:
        for i in range(9):
            for x in b'ACGT':
                yield u[:i]+bytes([x])+u[i:]
    elif len(u) == 10:
        for i in range(10):
            yield u[:i]+u[i+1:]


def affinity(a,b):
    left, right = a.corrected_exons,b.corrected_exons
    d = abs(left[-1][1]-right[-1][1])
    if d>8 or left[-2][1]!=right[-2][1] or left[-1][0]!=right[-1][0]:
        return -100
    w,u,_ = a.evidence
    v,t,_ = b.evidence
    overlap = sum(exp(w[k]+v[k]) for k in w if k in v)
    common = log(overlap+1e-30)
    if common < -13:
        return -100
    exact = abs(left[0][0]-right[0][0])<=8
    # Less evidence from an endpoint recurrent among unrelated molecules.
    return (common + 3.9*exact - 2.55*lib.distance9(u,t)
            + log((9-d)/5))


def position(m):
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
    return (median(sample), 8.3 + 10 / len(sample)**.5) if sample else (118, 65)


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
                    likelihood = .08 + 32*exp(-.5*z*z) if 21 <= width <= 214 else .0005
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


class Filter(UMIFilter):
    def __init__(self):
        super().__init__()
        self.history = defaultdict(lambda:defaultdict(list))
        self.assigned = {}
        self.offsets = defaultdict(list)
        self.claims = defaultdict(dict)

    def _construct_umi_dict(self, molecule_list):
        # Every reporting interval is reconstructed independently.
        self.history.clear()
        self.assigned.clear()
        self.offsets.clear()
        self.claims.clear()
        sr = defaultdict(dict)
        for b,u,count in self.short_reads:
            sr[b][u.encode()] = count
        cache = self.history[self.gene]
        bins = defaultdict(list)
        # Grow a latent partition. Only the new observations can be
        # committed, even when a stronger consensus changes the latent call.
        pending = {}
        freq = Counter(n.corrected_exons[-1][1] for bucket in cache.values()
                       for group in bucket for n in group)
        freq.update(n.corrected_exons[-1][1] for n in molecule_list)
        def clarity(m):
            w,u,_ = m.evidence
            return max(w.values()) - abs(len(u)-9)
        ordered = sorted(molecule_list,key=clarity,reverse=True)
        for m in ordered:
            end = m.corrected_exons[-1][1]
            neighbors = sum(freq[i] for i in range(end-8,end+9))
            best = -10.6 + min(4.8,1.45*log(1+neighbors/6))
            hit = None
            for bucket in range((end-8)//9,(end+8)//9+1):
                for group in cache[bucket]:
                    w = max(affinity(m,n) for n in group)
                    if w>best:
                        hit,best = group,w
            if hit is None:
                hit = []
                cache[end//9].append(hit)
            hit.append(m)
            pending[m.read_id] = hit
        start = molecule_list[0].read_id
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
                risk > -.85 or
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
