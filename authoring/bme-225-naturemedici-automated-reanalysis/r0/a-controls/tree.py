from math import log, exp, log1p, inf
from itertools import combinations
from collections import defaultdict

def linkage(case, use_reads):
    # Reliability of a pair accounts for a shared junk indicator.
    # Pool repeat observations in log odds; high arity reads contribute
    # total edge weight proportional to their independent contrasts.
    edges = defaultdict(float)
    if use_reads:
        for bad, calls in case['fragments']:
            for (i,x,a),(j,y,b) in combinations(calls,2):
                p = bad*.5+(1-bad)*(a+b-2*a*b)
                edges[i,j] += (1 if x==y else -1)*(log1p(-p)-log(p) if p else inf)*2/len(calls)
    blocks = {}
    forced = []
    for i,s in enumerate(case['sites']):
        if s['phase']:
            ps,x = s['phase']
            j,y = blocks.setdefault(ps,(i,x))
            if i!=j:
                forced.append((i,j,(0.,-inf) if x==y else (-inf,0.)))
    # Maximum information spanning forest. Hard constraints first.
    n = len(case['sites'])
    parent = list(range(n))
    graph = [[] for _ in range(n)]
    def root(i):
        while parent[i]!=i:
            i=parent[i]
        return i
    for (i,j),w in sorted(edges.items(),key=lambda x:-abs(x[1])):
        # Log probabilities of equal and opposite origin, respectively.
        z = -log1p(exp(-abs(w)))
        forced.append((i,j,(z+min(0.,w), z-max(0.,w))))
    for i,j,p in forced:
        a,b=root(i),root(j)
        if a!=b:
            parent[a]=b
            graph[i].append((j,p))
            graph[j].append((i,p))
    # Join disconnected components with uninformative links.
    for i in range(n):
        if root(i)==i and root(i)!=root(0):
            graph[0].append((i,(log(.5),)*2))
            graph[i].append((0,(log(.5),)*2))
    return graph

def conditional(graph, table, pairs):
    n = len(table)
    # Orient the tree, then sum descendant likelihoods given each origin.
    order = [0]
    pred = {0:-1}
    children = [[] for _ in graph]
    for i in order:
        for j,p in graph[i]:
            if j != pred[i]:
                order.append(j)
                pred[j]=i
                children[i].append((j,p))
    ll = [[a[0],b[0]] for a,b in table]
    cond = [None]*n
    def combine(a,b):
        peak=max(a,b)
        if peak == -inf:
            return -inf, 0.
        u,v=exp(a-peak),exp(b-peak)
        return peak+log(u+v),v/(u+v)
    for i in reversed(order):
        for j,(same,flip) in children[i]:
            a,b=ll[j]
            u,p0=combine(a+same,b+flip)
            v,p1=combine(a+flip,b+same)
            cond[j]=(p0,p1)
            ll[i][0]+=u
            ll[i][1]+=v
    mass,root=combine(*ll[0])
    # Binary conditional means are affine. Transfer covariances from
    # each ancestor to all its descendants to get arbitrary pair laws.
    mean = [root]+[0.]*(n-1)
    cov = [[0.]*n for _ in graph]
    cov[0][0]=mean[0]*(1-mean[0])
    for idx,i in enumerate(order[1:],1):
        a,b=cond[i]
        mean[i] = a+(b-a)*mean[pred[i]]
        cov[i][i] = mean[i]*(1-mean[i])
        for j in order[:idx]:
            cov[j][i]=cov[i][j]=(b-a)*cov[pred[i]][j]
    out = []
    for i,j in pairs:
        both=mean[i]*mean[j]+cov[i][j]
        a,b=mean[i]-both,mean[j]-both
        out.extend([a+b,a*table[i][1][1]*table[j][0][1]+b*table[i][0][1]*table[j][1][1]])
    return mass,mean+out

def estimate(case,pairs):
    graph=linkage(case,USE_READS)
    results=[conditional(graph,t,pairs) for t in emissions(case, log_space=True)]
    best=max(a for a,_ in results)
    w=[exp(a-best) for a,_ in results]
    total=sum(w)
    avg=[min(1.,max(0.,sum(a*b for a,b in zip(w,v))/total)) for v in zip(*(x for _,x in results))]
    n=len(graph)
    return avg[:n],[[p,min(p,max(0,q if case['affected'] else p-q))] for p,q in zip(avg[n::2],avg[n+1::2])]
