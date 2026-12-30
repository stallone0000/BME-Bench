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


def infer(group, sr, old):
    rows = [m.evidence for m in group]
    scores = {b:sum(w.get(b,-17) for w,_,_ in rows)
              for b in set().union(*(w for w,_,_ in rows))}
    top = max(scores,key=lambda b:(scores[b],b))
    best = float('-inf')
    answer = None
    # A new molecule has a uniform UMI prior. A library observation is an
    # alternative prior concentrated on one sequence, diluted by local depth.
    for b,score in sorted(scores.items()):
        if score < scores[top]-14:
            continue
        libset = sr[b]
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
            if u in libset:
                v += 11.8 - log(len(libset)+1) + .48*log(libset[u])
            value = v+score+min(1.5,old[b,u]*.8)
            if value>best:
                best = value
                answer = b,u
    return answer or (top,b'AAAAAAAAA')


class Filter(UMIFilter):
    def __init__(self):
        super().__init__()
        self.history = defaultdict(lambda:defaultdict(list))
        self.assigned = {}
        self.committed = defaultdict(lambda: defaultdict(list))

    def _construct_umi_dict(self, molecule_list):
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
        for m in ordered:
            group = pending[m.read_id]
            if group[-1] is not m:
                continue
            old = Counter(self.assigned[n.read_id] for n in group if n.read_id < start)
            b,u = infer(group,sr,old)
            for n in group:
                if n.read_id >= start:
                    self.assigned[n.read_id] = b,u
                    bins[b,u.decode()].append(n)

        # Guard against recombination. Prefer a family with multiple
        # compatible observations over a competing singleton at another site.
        history = self.committed[self.gene]
        result = {}
        for key, reads in bins.items():
            calls = history[key] + reads
            kept = []
            start = self.fragment_starts.get(key)
            for m in reads:
                blocks = m.corrected_exons
                end = blocks[-1][1]
                def agrees(other):
                    ob = other.corrected_exons
                    return (abs(ob[-1][1]-end)<=8 and
                            ob[-2][1]==blocks[-2][1] and ob[-1][0]==blocks[-1][0])
                peers = sum(map(agrees, calls))
                if peers == 1:
                    if start is not None and not (21 <= end-start <= 214):
                        continue
                    if len(calls)>=3 or history[key]:
                        continue
                kept.append(m)
            if kept:
                result[key] = sorted(kept, key=lambda m:m.read_id)
                history[key].extend(kept)
        return result
