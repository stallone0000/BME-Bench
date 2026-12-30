"""Deterministic stratified posterior draws. Times measured in days."""
import random
from math import sin, cos, pi

REGIMES = ['serial','knot-mergers','nested-marks','pruned','switch-burst','remote-dates',
           'bottleneck','recurrent','coincident','stem','mixed-curves','wide']
SIZES = [(128,48,24,2,8),(192,72,31,7,12),(160,80,29,5,10),
         (192,96,36,9,12),(128,56,40,4,8),(160,64,32,6,10),
         (192,84,45,12,12),(160,72,35,8,10),(128,52,30,5,8),
         (144,60,25,3,6),(192,108,48,11,12),(256,128,64,10,8)]

def ensemble(r):
    d,n,t,m,f = SIZES[r]
    g = 5+r%3
    rng = random.Random(891073+r)
    off = [-99900,99800][r%2] if r in (5,10) else 0
    knots = [off+10+80*i/(m-1) for i in range(m)]
    probes = sorted([off-8,off+121,knots[0],knots[-1],knots[-1]] +
                    [off+6+98*i/(t-6) for i in range(t-5)])
    if r==9:
        probes[:5] = [off-15]*5
    ids = list(range(n))
    rng.shuffle(ids)
    clades = [ids[i::4] for i in range(4)]
    groups = ([c[:3] for c in clades]+[ids[:2],ids[2:4],ids])[:g]
    if r in (2,8):
        groups[0] = clades[0][:2]
        groups[1] = clades[0][:5]
        groups[-1] = ids[::-1]
    tips = [off+95+(0 if r==8 else rng.randrange(17)) for _ in ids]
    yield (d,n,g,t,m,f),probes,knots,groups
    modes = rng.choices(range(f+5), weights=range(1,f+6), k=d)
    rng.shuffle(modes)
    for j,mode in enumerate(modes):
        base = random.Random(9301*r+mode)
        kind = 1+(mode%2 if r>=10 else (1-r%2))
        state = mode%2
        shift = rng.uniform(-8,8)
        dates = tips.copy()
        parent = [-1]*(2*n-1)
        def join(a,b,day):
            parent[a]=parent[b]=len(dates)
            dates.append(off+day)
            return len(dates)-1
        roots=[]
        for k,clade in enumerate(clades):
            pool = clade.copy()
            while len(pool)>1:
                a,b = [pool.pop(base.randrange(len(pool))) for _ in range(2)]
                day = 36+55*len(pool)/len(clade)+base.uniform(-6,6)+shift
                if r==8: day = 36+int(54*len(pool)/len(clade))
                pool.append(join(a,b,min(day,min(dates[a],dates[b])-off-0.5)))
            roots.append(pool[0])
        a = join(*roots[:2],10 if r in (1,8) else base.uniform(8,22))
        b = join(*roots[2:],10 if r==8 else base.uniform(9,23))
        root = join(a,b,0)
        level = rng.uniform(-.42,.42)
        target = [5.6+level+base.uniform(-.45,.45)+.7*sin(i+mode)+rng.uniform(-.23,.23)
                  for i in range(m)]
        if r==6: target[3:5]=[2.6,3.1]
        if r==5: target[:2]=[6,6+1e-13]
        if r==9: target[-1]=15
        source = [v+(.00012 if r==6 else .00055)*cos(i+mode+0.7*j) for i,v in enumerate(target)]
        if r==9: source[-1]=15
        # Keep at least one child visible at each informative split.
        masked_parents=set()
        missing=set()
        safe={0}
        u=0
        while u!=root:
            u=parent[u]
            safe.add(u)
        flips=[[] for _ in parent]
        flags=[0]*len(parent)
        for i in reversed(range(root)):
            p=parent[i]
            if p in missing:
                missing.add(i)
                continue
            if p not in masked_parents and i not in safe and i not in roots and i<a and base.random() < (.12 if r==3 else .026):
                masked_parents.add(p)
                flags[i]=1
                missing.add(i)
                continue
            count = base.randrange(1,6) if r==7 else int(base.random()<.29)
            if rng.random() < (.28 if i in roots else .06): count+=1
            if r==4 and i==a: count=256
            for h in range(count):
                fraction=(h+base.uniform(.2,.8)+rng.uniform(-.09,.09))/count
                flips[i].append(dates[p]+fraction*(dates[i]-dates[p]))
        yield kind,state,source,target,parent,dates,flags,flips
