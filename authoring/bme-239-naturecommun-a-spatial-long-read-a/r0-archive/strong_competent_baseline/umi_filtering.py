from families import UMIFilter
from caller import lib,Array,profile
from collections import defaultdict,Counter

def alternatives(u):
    if len(u)==9:
        yield u
        for i in range(9):
            for x in b'ACGT':
                yield u[:i]+bytes([x])+u[i+1:]
    elif len(u)==8:
        for i in range(9):
            for x in b'ACGT':
                yield u[:i]+bytes([x])+u[i:]
    elif len(u)==10:
        for i in range(10):
            yield u[:i]+u[i+1:]

def consensus(members,b):
    pool=set()
    profiles=[]
    for m in members:
        p,u=profile(m.evidence[2],b)
        profiles.append(p)
        pool.update(alternatives(u))
        if len(u)!=9:
            pool.update(alternatives((u+b'AA')[:9]))
            pool.update(alternatives((b'AA'+u)[-9:]))
    pool=sorted(x for x in pool if b'T' not in x[7:])
    if not pool:
        return 'AAAAAAAAA'
    n=len(pool)
    votes=(Array*n)()
    cand=b''.join(pool)
    for p in profiles:
        lib.vote(p,cand,n,votes)
    return pool[max(range(n),key=votes.__getitem__)].decode()

def partition(ms):
    # Sparse compatibility graph. Suppress accidental matches between
    # abundant genes with distinct endpoint and sequence evidence.
    by=defaultdict(list)
    freq=Counter(m.span for m in ms)
    match={}
    for i,m in enumerate(ms):
        probs,u,_=m.evidence
        # Full marginal read-level decision, then extent-aware UMI graph
        # within a spot. Endpoints coincident by chance get reduced support.
        b=max(probs,key=probs.get)
        for j in by[b]:
            match[j,i]=0.0
        by[b].append(i)
    edges=[]
    for (i,j),w in match.items():
        a,b=ms[i],ms[j]
        gap=abs(a.span-b.span)
        bonus=5.0 if gap<=8 else 0
        if max(freq[a.span],freq[b.span])>16: bonus*=.25
        e=lib.distance9(a.evidence[1],b.evidence[1])
        value=w+bonus-2.9*e
        if value>=-7.65:
            edges.append((value,i,j))
    groups={i:[i] for i in range(len(ms))}
    root=list(groups)
    for affinity,i,j in sorted(edges,reverse=True):
        x,y=root[i],root[j]
        if x==y: continue
        A,B=groups[x],groups[y]
        if len(A)>1 and len(B)>1:
            if affinity < -4.6: continue
        if len(A)+len(B)>12: continue
        for k in B: root[k]=x
        groups[x].extend(groups.pop(y))
    for group in groups.values():
        yield [ms[i] for i in sorted(group)]

class Filter(UMIFilter):
    def _construct_umi_dict(self, molecule_list):
        bins=defaultdict(list)
        for members in partition(molecule_list):
            maps=[m.evidence[0] for m in members]
            def joint(b):
                return sum(row.get(b,-15) for row in maps)
            b=max(dict.fromkeys(k for d in maps for k in d),key=joint)
            u=consensus(members,b)
            bins[b,u].extend(members)
        return {k:sorted(ms,key=lambda m:m.read_id) for k,ms in bins.items()}
