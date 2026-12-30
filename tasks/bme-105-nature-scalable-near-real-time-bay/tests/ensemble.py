"""Deterministic posterior ensembles and an independent event-sweep reference."""
from random import Random
from math import exp, expm1, log
from bisect import bisect_left
from collections import defaultdict
import numpy as np

families = ['serial','bottleneck','censored','homoplasy','synchronous','extrapolation']

def tree(r,n,tips,mode,variant):
    parent = [-1]*(2*n-1)
    dates = tips.copy()
    live = list(range(n))
    for i in range(n-1):
        # Preserve a few local clades, then mix the remaining branches.
        if i < 6:
            a,b = 2*i,2*i+1
        else:
            a,b = r.sample(live,2)
        live.remove(a)
        live.remove(b)
        live.append(i+n)
        parent[a]=parent[b]=i+n
        dates.append(-1-i if mode!=4 else min(-1-i//6,dates[a]-1,dates[b]-1))
    flags=[0]*len(parent)
    hidden=set()
    flips=[[] for _ in parent]
    for i in reversed(range(len(parent)-1)):
        p=parent[i]
        if p in hidden:
            hidden.add(i)
        elif (mode==2 and i==n) or (i<n and i>3 and r.random() < (.55 if mode==2 else .07)):
            flags[i]=1
            hidden.add(i)
        else:
            count = 256 if mode==3 and i==2 else r.randrange(6 if mode==3 else 3)
            flips[i]=sorted(dates[p]+(dates[i]-dates[p])*u/4096 for u in r.sample(range(1,4096),count))
    return parent,dates,flags,flips

def reference(nodes,groups,state,kind,x,s,y,probes):
    parent,date,flags,flips=nodes
    n=(len(parent)+1)//2
    B=2*len(groups)+2
    masks=[1<<i for i in range(n)]+[0]*(n-1)
    delta=defaultdict(int)
    for i,p in enumerate(parent):
        if p>=0:
            masks[p] |= masks[i]
        delta[date[i]] += 1 if i>=n else -1
    marks={}
    for g,group in enumerate(groups):
        m=sum(1<<i for i in group)
        marks.setdefault(next(i for i,a in enumerate(masks) if a&m==m),g)
    events=defaultdict(list)
    bits=[state]*len(parent)
    absent=set()
    for i in reversed(range(len(parent)-1)):
        p=parent[i]
        if flags[i] or p in absent:
            absent.add(i)
            continue
        ancestor=p
        while ancestor>=0 and ancestor not in marks:
            ancestor=parent[ancestor]
        label=marks.get(ancestor,len(groups))
        bit=bits[p]
        start=date[p]
        for end in flips[i]+[date[i]]:
            b=2*label+bit
            events[start].append((b,1))
            events[end].append((b,-1))
            start=end
            bits[i]=bit
            bit^=1
    def value(t,v):
        j=bisect_left(x,t)
        if j==len(x): return v[-1]
        if not j or kind==1: return v[j]
        return v[j-1]+(v[j]-v[j-1])*((t-x[j-1])/(x[j]-x[j-1]))
    # Split explicitly at every knot. A staircase segment uses its right endpoint.
    def area(a,b,v):
        z=value(b,v)
        d=z-value(a,v) if kind==2 else 0
        return (b-a)*exp(-z)*(expm1(d)/d if d else 1)
    ratio=sum(value(t,s)-value(t,y) for t in date[n:])
    k=1
    prev=None
    for t in sorted(set(delta)|set(x)):
        if k>1: ratio+=k*(k-1)/2*(area(prev,t,s)-area(prev,t,y))
        k+=delta[t]
        prev=t
    prob=np.zeros(B)
    prob[B-2+state]=1
    counts=np.zeros(B)
    out=[]
    visible=0
    for t in sorted(set(events)|set(probes)|set(x)):
        if visible:
            prob+=(-expm1(-visible*area(prev,t,y)))*(counts/visible-prob)
        out.extend([prob.copy() for _ in range(probes.count(t))])
        for b,step in events[t]:
            counts[b]+=step
            visible+=step
        prev=t
    return ratio,np.array(out).T

def generate(index,path):
    mode=index%6
    r=Random(387471+index)
    D=[128,154,183,217,224,256][mode]
    F=[6,8,10,12,9,11][mode]+(index//6 if mode<3 else 0)
    N=[48,64,83,96,108,128][mode]
    G=5+index%3
    T=[24,31,37,44,53,64][mode]
    M=[2,12,7,5,9,6][mode]
    tips=[0 if mode==4 else r.randrange(12) for _ in range(N)]
    span=N if mode!=4 else 23
    x=[-span+3+round((span-1)*i/(M-1)) for i in range(M)]
    times=sorted([-span-8, -1,-1, 22]+[r.randint(-span,11) for _ in range(T-4)])
    if mode==5: times[0],times[-1]=-100000,100000
    groups=[[0,1],[2,3],[0,1,2],[2,3,0,1],[4,5],[6,7],[8,9]][:G]
    if mode==4: groups[-1]=list(range(N))
    variants=3 if F<9 else 4
    trees=[tree(r,N,tips,mode,i) for i in range(variants)]
    ratios=[]
    curves=[]
    with open(path,'w') as stream:
        def row(*args): print(*args,file=stream)
        row(D,N,G,T,M,F)
        row(*times)
        row(*x)
        for g in groups: row(len(g),*g)
        for i in range(D):
            variant=i%variants
            nodes=trees[variant]
            kind=1+(variant+index)%2
            state=(variant+index//6)%2
            amplitude=r.uniform(-.24,.24)
            y=[log(span*N*.24)+amplitude+(.55 if j%2 else -.55)*(3 if mode==1 else 1)
               for j in range(M)]
            s=[z+r.uniform(-.002,.002) for z in y]
            if i==0: s=y.copy()
            row(kind,state)
            row(*s)
            row(*y)
            for p,t,f,h in zip(*nodes): row(p,t,f,len(h),*h)
            ratio,curve=reference(nodes,groups,state,kind,x,s,y,times)
            ratios.append(ratio)
            curves.append(curve)
    return np.array(ratios),np.array(curves),F
