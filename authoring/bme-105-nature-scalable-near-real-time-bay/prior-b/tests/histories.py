import random
import math
import bisect
import numpy as np

# D,N,G,T,M,F
sizes = [(224,48,5,24,2,11),(240,69,6,41,6,12),(256,96,7,64,12,12),
         (232,88,5,38,7,12),(256,128,6,53,8,11),(248,75,7,47,4,12),
         (240,60,5,32,5,12),(256,84,6,40,9,12),(248,100,7,50,10,11),
         (256,72,5,37,6,12),(240,92,6,48,7,12),(256,106,7,55,11,12)]
names = ['step knots','smooth growth','serial sampling','masked ancestors',
         'flip bursts','nested sets','shared dates','bottleneck','sparse marker',
         'translated clock','near flat','mixed revisions']

def reference(nodes, groups, bit, probes, knots, mode, src, dst):
    # Accumulate descendant bit masks in index order, including hidden tips.
    masks = [1 << i for i in range(len(nodes))]
    for i,(parent,*_) in enumerate(nodes[:-1]):
        masks[parent] |= masks[i]
    marks = {}
    for j,g in enumerate(groups):
        need = sum(1 << i for i in g)
        marks.setdefault(next(i for i,m in enumerate(masks) if m & need == need), j)
    B = 2*(len(groups)+1)
    root = len(nodes)-1
    paths = {root:(len(groups),bit)}
    changes = {}
    for i in reversed(range(root)):
        p,end,missing,flips = nodes[i]
        if missing or p not in paths:
            continue
        label,state = paths[p]
        label = marks.get(p,label)
        start = nodes[p][1]
        for stop in flips+[end]:
            b = 2*label+state
            changes.setdefault(start,[]).append((b,1))
            changes.setdefault(stop,[]).append((b,-1))
            start,state = stop,1-state
        paths[i] = label,1-state

    def logsize(t,y):
        k = bisect.bisect_left(knots,t)
        if k==0 or k==len(y) or mode==1:
            return y[min(k,len(y)-1)]
        return y[k-1]+(y[k]-y[k-1])*(t-knots[k-1])/(knots[k]-knots[k-1])
    # Partition at every knot so a single analytic integral suffices.
    def hazard(a,b,y):
        z = logsize(b,y)
        u = z-logsize(a,y) if mode==2 else 0
        return (b-a)*math.exp(-z)*(math.expm1(u)/u if u else 1)
    dates = {}
    terms = []
    for i,(_,t,*_) in enumerate(nodes):
        internal = i>=root//2+1
        dates[t] = dates.get(t,0)+(1 if internal else -1)
        if internal:
            terms.append(logsize(t,src)-logsize(t,dst))
    k = 1
    prev = min(knots[0],nodes[-1][1])
    for t in sorted(set(dates).union(knots)):
        if k>=2:
            terms.append(math.comb(k,2)*(hazard(prev,t,src)-hazard(prev,t,dst)))
        k += dates.get(t,0)
        prev = t
    assert k==0

    # Integrate from the known stem distribution, updating all coordinates.
    dist = np.zeros(B)
    dist[B-2+bit] = 1
    active = np.zeros(B)
    k = 0
    rows = {}
    prev = min(probes[0],knots[0],nodes[-1][1])
    for t in sorted(set(changes).union(probes,knots)):
        if k:
            h = k*hazard(prev,t,dst)
            dist = math.exp(-h)*dist + (-math.expm1(-h)/k)*active
        rows[t] = dist
        for b,step in changes.get(t,()):
            active[b] += step
            k += step
        prev = t
    return math.fsum(terms), np.stack([rows[t] for t in probes],axis=1)

def generate(case,stream):
    r = random.Random(801703+case*919)
    D,N,G,T,M,F = sizes[case]
    def emit(*args):
        print(*args,file=stream)
    shift = -99000 if case==9 else 0
    probes = [shift+round(22+81*j/(T-1),5) for j in range(T)]
    if case in (2,5,9):
        probes[0] = shift-10
    probes[T//2] = probes[T//2-1]
    knots = [shift+round(18+65*j/(M-1),5) for j in range(M)]
    emit(D,N,G,T,M,F)
    emit(*probes)
    emit(*knots)
    C = G-2 if case in (3,5,8,11) else G-1
    groups = [[2*j,2*j+1] for j in range(C)]
    groups += [[0,1,2,3]] if case in (5,8) else [list(range(N))]
    if len(groups)<G:
        groups.append([1,0])
    for g in groups:
        emit(len(g),*g)
    tips = [shift+(90 if case==6 else r.randint(76 if case==2 else 84,100)) for _ in range(N)]
    ratios,joints = [],[]
    for d in range(D):
        mode = 1 if case in (0,6) else 2 if case in (1,7,10) else 1+d%2
        bit = r.randrange(2)
        base = math.log(3.6*N)+r.uniform(-.23,.23)
        dst = [base+r.uniform(-.24,.24) for _ in knots]
        if case==7:
            dst[M//2] -= 1.6
        if case==10:
            dst = [base+(j%3)*1e-12 for j in range(M)]
        src = [v+r.uniform(-.003,.003) for v in dst] if d%17 else dst
        emit(mode,bit)
        emit(*src)
        emit(*dst)
        nodes = [[-1,t,0,[]] for t in tips]
        def merge(pair,t):
            for i in pair:
                nodes[i][0] = len(nodes)
            nodes.append([-1,shift+t,0,[]])
            return len(nodes)-1
        bins = [g.copy() for g in groups[:C]]
        for i in range(2*C,N):
            r.choice(bins).append(i)
        clades = []
        for pool in bins:
            left,right = [pool[0]],[pool[1]]
            for i in pool[2:]:
                r.choice([left,right]).append(i)
            for side in (left,right):
                for t in sorted((r.uniform(27,72) for _ in side[1:]),reverse=True):
                    r.shuffle(side)
                    side.append(merge([side.pop(),side.pop()],t))
            clades.append(merge(left+right,18 if case in (0,6) else r.uniform(15,24)))
        if case in (5,8):
            clades[:2] = [merge(clades[:2],14)]
        while len(clades)>1:
            r.shuffle(clades)
            clades.append(merge([clades.pop(),clades.pop()],2*(len(clades)-1)))
        hidden = set()
        flagged_parents = set()
        for i in reversed(range(len(nodes)-1)):
            p,t,_,flips = nodes[i]
            if p in hidden:
                hidden.add(i)
            elif p not in flagged_parents and i!=0 and (i<N or nodes[i][1]>shift+30) and r.random() < (
                    .15 if case==3 else .07 if case==11 else .025):
                flagged_parents.add(p)
                nodes[i][2] = 1
                hidden.add(i)
            else:
                n = 256 if case==4 and i==0 else (r.randint(2,6) if case==4 else 1) if r.random() < (
                    .02 if case==8 else .23 if case==4 else .105) else 0
                lo = nodes[p][1]
                flips.extend(sorted(r.uniform(lo,t) for _ in range(n)))
        for p,t,m,f in nodes:
            emit(p,t,m,len(f),*f)
        ratio,joint = reference(nodes,groups,bit,probes,knots,mode,src,dst)
        ratios.append(ratio)
        joints.append(joint)
    return np.array(ratios),np.array(joints)
