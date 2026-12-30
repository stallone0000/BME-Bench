"""Online linkage of mapped fragments and split-library observations."""
from collections import defaultdict, Counter
from math import log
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
    common = max((w[k]+v[k] for k in w if k in v),default=-100)
    if common < -13:
        return -100
    exact = abs(left[0][0]-right[0][0])<=8
    return common + 3.9*exact - 2.6*lib.distance9(u,t) - d*.16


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
                v += 10.4 - log(len(libset)+1) + .48*log(libset[u])
            value = v+score+min(2.5,old[b,u]*1.1)
            if value>best:
                best = value
                answer = b,u
    return answer or (top,b'AAAAAAAAA')


class Filter(UMIFilter):
    """Call each read against short-library candidates and earlier molecules.

    Carry forward endpoint and count support for each committed key.
    Reconcile uncertain copies with supported calls in the current batch.
    """
    def __init__(self):
        super().__init__()
        self.archive = defaultdict(lambda:defaultdict(list))

    def _construct_umi_dict(self, molecule_list):
        sr = defaultdict(dict)
        for b,u,count in self.short_reads:
            sr[b][u.encode()] = count
        cache = self.archive[self.gene]
        bins = defaultdict(list)
        def rank(m):
            w,u,_ = m.evidence
            return max(w.values()) - abs(len(u)-9)
        for m in sorted(molecule_list, key=rank, reverse=True):
            end = m.corrected_exons[-1][1]
            old = Counter()
            extra = defaultdict(dict)
            for bucket in range((end-8)//9,(end+8)//9+1):
                for n,b,u in cache[bucket]:
                    score = affinity(m,n)
                    if score >= -6.4:
                        old[b,u] += 1
                        extra[b][u] = max(extra[b].get(u,0), int(min(100,8*2**(score+5))))
            prior = {b:sr[b] | extra[b] for b in m.evidence[0]}
            b,u = infer([m],prior,old)
            bins[b,u.decode()].append(m)
            cache[end//9].append((m,b,u))
        return {k:sorted(ms,key=lambda m:m.read_id) for k,ms in bins.items()}
