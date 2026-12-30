"""Generate diploid derivatives and independent synthetic measurement pairs."""
from pathlib import Path
import random
import numpy as np

REF = [list(map(int, row.split())) for row in
       Path(__file__).with_name('reference.tsv').read_text().splitlines()[1:]]
# chromosome count, pieces per arm, p-arm fraction, circle rate, terminal
# translocation fraction, boundary dispersion, total & allelic noise, dropout
PANELS = [
    (8, 8,.00,.45,.60,.08,.19,.56,.09),
    (8,10,.80,.55,.85,.12,.22,.48,.14),
    (8, 9,.35,.32,.70,.05,.16,.68,.16),
    (10,8,.25,.65,.45,.09,.24,.52,.12),
    (8,10,.55,.40,.65,.14,.21,.60,.08),
    (8, 9,.30,.50,.95,.04,.15,.53,.21),
    (10,9,.15,.34,.75,.08,.25,.49,.15),
    (8, 8,.75,.62,.80,.10,.18,.71,.09),
    (8,10,.25,.42,.35,.06,.20,.57,.18),
    (10,8,.45,.54,.90,.11,.23,.63,.12),
    (8, 9,.60,.36,.55,.07,.17,.52,.17),
    (10,9,.50,.59,.75,.13,.22,.55,.16),
]

def case(seed, panel):
    r = random.Random(seed)
    count,n,p_arm,circle,transfer,jitter,st,sc,drop = PANELS[panel]
    jitter *= .3
    chromosomes, segments, windows = [], [], []
    for c,L,_,cs,ce,t1,t2 in r.sample(REF,count):
        chromosomes.append((c,L,cs,ce,r.uniform(.17,.48)))
        left = r.random()<p_arm and cs-t1>12000000
        # Work from the centromere outward in arm coordinates.
        start,end = (L-cs+1,L-t1) if left else (ce,t2-1)
        step = (end-start)/n
        def orient(a,b):
            return (L+1-b,L+1-a) if left else (a,b)
        for h in range(2):
            boundaries = [0]+[round(start+step*(i+r.uniform(-jitter,jitter)))
                              for i in range(1,n)]+[L]
            for i,(a,b) in enumerate(zip(boundaries,boundaries[1:])):
                lo,hi = orient(a+1,b)
                segments.append((c,h,lo,hi,int(left)))
        for i in range(n):
            # Half-bin assays and overlapping smoothed depth.
            for offset,width in [(0,.5),(.5,.5)]:
                if r.random()<drop: continue
                a = round(start+step*(i+offset))
                b = round(start+step*(i+offset+width))
                lo,hi = orient(a+1,b)
                mult = r.uniform(.8,1.25)
                windows.append((c,lo,hi,.65*st*mult,2.7*sc*mult*(4 if r.random()<.19 else 1)))
    # Randomize identifiers before drawing any latent labels.
    ids = list(range(len(segments)))
    r.shuffle(ids)
    intervals = [None]*len(ids)
    for idx,(c,h,a,b,_) in zip(ids,segments):
        intervals[idx]=(c,h,a,b)
    links, sites, paths = [], [], []
    def insert(parts, closed=False, bridge=False):
        seq=[]
        for j in parts:
            idx,rev=ids[j],segments[j][-1] if j%n in (0,n-1) else r.randrange(2)
            seq.append((idx,rev))
        for (u,a),(v,b) in zip(seq,seq[1:]+seq[:int(closed)]):
            links.append((2*u+1-a,2*v+b))
        if bridge:
            for j,(idx,rev) in zip(parts,seq):
                c,h,lo,hi=intervals[idx]
                if j%n==0:
                    _,_,_,cs,ce,_,_=REF[c-1]
                    if rev: hi=cs-1
                    else: lo=ce+1
                for q in (.24,.71):
                    site=lo+int((hi-lo)*(q+r.uniform(-.11,.11)))
                    sites.append((idx,site,r.uniform(.45,1.6)))
        paths.append((seq,closed,bridge))
    # Local exchange and cross-chromosome joining. Preserve both centromeres.
    extra=[i*n+1 for i in range(2*count)]
    for i in range(1,count):
        if r.random()<transfer:
            u,v=2*i-1,2*i
            extra[u],extra[v]=extra[v],extra[u]
    for i in range(2*count):
        insert([i*n,extra[i]],bridge=True)
        insert([i*n+n-1])
    for i in range(0,count,2):
        pool=[j*n+k for j in range(2*i,2*i+4) for k in range(2,n-1)]
        r.shuffle(pool)
        while pool:
            size=min(len(pool),r.choices([1,2,3],[.43,.44,.13])[0])
            insert([pool.pop() for _ in range(size)],r.random()<circle)
    r.shuffle(sites)
    r.shuffle(links)
    links=[x if r.randrange(2) else x[::-1] for x in links]
    # Match the deterministic path numbering in the engine.
    def key(path):
        seq,closed,bridge=path
        idx,rev=seq[0]
        if bridge: return 0,2*idx+rev
        if closed: return 2,2*min(j for j,_ in seq)
        j,b=seq[-1]
        if len(seq)==1 and (intervals[j][2]==1 or intervals[j][3]==REF[intervals[j][0]-1][1]):
            return 0,2*j+1-b
        return 1,min(2*idx+rev,2*j+1-b)
    paths.sort(key=key)
    labels, groups, effects = [], [], []
    for seq,closed,bridge in paths:
        by_id=dict(seq)
        choices=[s for s in sites if s[0] in by_id]
        if bridge:
            group=0
            probs=[w/2 for j,x,w in choices for _ in range(2)]
        elif closed:
            group=2
            probs=[.25,.5,.25]
        else:
            group=1
            probs=[.5,.5]
        groups.append(group)
        labels.append(r.choices(range(len(probs)),probs)[0])
        for b in range(len(probs)):
            change=[]
            if bridge:
                target,cut,_=choices[b//2]
                active=False
                sign=2*(b%2)-1
            else:
                active=True
                sign=b-1 if closed else 2*b-1
            for j,rev in seq:
                c,h,lo,hi=intervals[j]
                if not active and j==target:
                    active=True
                    if rev: hi=cut
                    else: lo=cut+1
                if active and sign: change.append((c,h,lo,hi,sign))
            effects.append(change)
    flips={}
    for c,*_,prob in chromosomes:
        flips[c]=int(r.random()<prob)
        labels.append(flips[c])
        groups.append(3)
    # Integrate the reciprocal deviations on the reference, independent of C++.
    columns = {}
    for j,(c,lo,hi,_,_) in enumerate(windows):
        columns.setdefault(c,[]).append((j,lo,hi))
    matrix=np.zeros((len(effects),2*len(windows)))
    for k,change in enumerate(effects):
        for c,h,a,b,sign in change:
            for j,lo,hi in columns[c]:
                overlap=min(hi,b)-max(lo,a)+1
                if overlap>0: matrix[k,2*j+h]+=sign*overlap/(hi-lo+1)
    sizes=[(8,2,3,2)[g] for g in groups]
    truth=np.zeros(sum(sizes))
    truth[np.cumsum(sizes)-sizes+labels]=1
    z=truth[:len(effects)]@matrix
    measurements=[]
    for (c,lo,hi,s,d),u,v in zip(windows,z[::2],z[1::2]):
        measurements.append((c,lo,hi,r.gauss(u+v,s),r.gauss((u-v)*(1-2*flips[c]),d),s,d))
    rows=[chromosomes,intervals,links,sites,measurements]
    pack=lambda row:' '.join(map(str,row))+'\n'
    data=pack(map(len,rows))+''.join(pack(row) for block in rows for row in block)
    return data,(np.array(groups),np.array(sizes),truth,matrix,z)
