import random, math

# name, draws, tips, groups, probes, knots, cache
CASES = [
 ('synchronous',128,48,5,24,2,6), ('serial',192,72,6,31,6,7),
 ('nested',180,64,7,41,5,8), ('attrition',216,80,5,36,7,9),
 ('bursts',210,60,6,40,9,10), ('bottleneck',220,88,7,48,8,11),
 ('plateau',208,96,6,47,12,12), ('offset',224,68,5,50,4,8),
 ('ties',232,120,7,55,6,9), ('reversals',240,84,6,61,10,10),
 ('sparse',248,100,5,38,3,11), ('radiation',256,128,7,64,12,12)]
def generate(q, stream):
    name,D,N,G,T,M,F=CASES[q]
    rng=random.Random(938103+q*719)
    def emit(*args): print(*args,file=stream)
    shift=[0,-20,18,10,0,5,0,-99900,0,0,90000,-10][q]
    knots=[shift+round(4+32*j/(M-1),5) for j in range(M)]
    probes=sorted([shift-1,shift+50,*knots[:2]]+
                  [shift+round(2+40*j/(T-5),3) for j in range(T-4)])
    probes[3]=probes[2]
    blocks=[list(range(j*N//4,(j+1)*N//4)) for j in range(4)]
    groups=[b[:2]+[b[-1]] for b in blocks]+[[0,N-1],blocks[1][:2],list(range(N))]
    if q in (2,8,11): groups[0],groups[5]=groups[5],groups[0]
    groups=groups[:G]
    emit(D,N,G,T,M,F); emit(*probes); emit(*knots)
    for group in groups: emit(len(group),*group)
    # Partial topology uncertainty within each of four clades.
    random_pool={0:2,1:10,4:8,5:4}.get(q,N)
    broad=q in (3,7,10)
    intermediate=q in (8,11)
    amplitude,revision,jitter=((.36,.0015,2) if broad else
                               (.36,.0003,1) if intermediate else (.65,.00004,.35))
    for d in range(D):
        u,v,w,z=[rng.uniform(-1,1) for _ in range(4)]
        kind=1 if q in (0,8) else 2 if q in (1,6) else 1+d%2
        state=int(u>0) if broad or intermediate else 1 if q==5 else int(d%F < F//2)
        target=[3.45+amplitude*v+.13*w+(.8 if q==5 else .23)*math.sin(j*1.6+q) for j in range(M)]
        if q==6: target=[target[0]+j*1e-12 for j in range(M)]
        source=[x+revision*z for x in target]
        if q==0 and d%5==0: source=target
        times=[shift+40+(0 if q==0 else i%5) for i in range(N)]
        parent=[-1]*(2*N-1)
        def merge(a,b,t):
            parent[a]=parent[b]=len(times)
            times.append(shift+t)
            return len(times)-1
        roots=[]
        for j,block in enumerate(blocks):
            pool=block.copy()
            if q in (2,8,11) and j==1:
                pool=[merge(*pool[:2],37)]+pool[2:]
            while len(pool)>2:
                a,b=pool[:2] if len(pool)>random_pool else rng.sample(pool,2)
                pool.remove(a); pool.remove(b)
                pool.append(merge(a,b,23+13*len(pool)/len(block)))
            roots.append(merge(*pool,16+1.1*j+jitter*w+v*(-1)**j))
        left=merge(*roots[:2],8+1.7*z)
        right=merge(*roots[2:],8 if q==8 else 10-1.5*z)
        root=merge(left,right,4)
        emit(kind,state); emit(*source); emit(*target)
        hidden=set()
        flags=set()
        if q in (3,10): flags.add(roots[3])
        for i in reversed(range(root)):
            if parent[i] in hidden: hidden.add(i)
            elif i in flags or (i<N and i%13==q):
                hidden.add(i); flags.add(i)
        for i in range(root):
            p=parent[i]
            if i in flags and p!=root and all(c in flags for c in range(p) if parent[c]==p):
                flags.difference_update(c for c in range(p) if parent[c]==p)
                flags.add(p)
                hidden.add(p)
        records=[]
        for i,t in enumerate(times):
            flips=[]
            if i!=root and i not in hidden:
                a=times[parent[i]]
                count=0
                if i in roots: count=int((roots.index(i)%2==0) != ((broad or q==5) and w>0))
                if i==left: count=1
                if i<N and i%6==0: count=2
                if i==right and q in (4,9): count=256 if q==4 else 17
                flips=[a+(t-a)*(j+.5+.28*u)/count for j in range(count)]
            emit(parent[i],t,int(i in flags),len(flips),*flips)
            records.append((parent[i],t,i in flags,flips))
        yield groups,probes,knots,kind,state,source,target,records
