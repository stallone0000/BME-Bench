import bisect
import math
from collections import defaultdict
import numpy as np
from workloads import ensemble

LIMITS = np.array([
    [0.0137, 0.0262, 0.0443, 0.0209, 0.2028],
    [0.0153, 0.0187, 0.0687, 0.0196, 0.1912],
    [0.0135, 0.0093, 0.0432, 0.0122, 0.1209],
    [0.0159, 0.014, 0.0851, 0.0184, 0.1838],
    [0.0244, 0.0177, 0.0902, 0.0307, 0.212],
    [0.0142, 0.0122, 0.0576, 0.0152, 0.153],
])

def evaluate(n,probes,x,groups,draw):
    kind,state,src,dst,par,time,flag,flips = draw
    def value(y,t):
        i=bisect.bisect_left(x,t)
        if not i or i==len(x) or kind==1:
            return y[min(i,len(x)-1)]
        return y[i-1]+(y[i]-y[i-1])*(t-x[i-1])/(x[i]-x[i-1])
    def hazard(y,l,h):
        # All intervals already split at knots.
        if kind==1:
            return (h-l)*math.exp(-value(y,h))
        a=value(y,l)
        delta=a-value(y,h)
        return (h-l)*math.exp(-a)*(math.expm1(delta)/delta if delta else 1.)
    def path(u):
        while u!=-1:
            yield u
            u=par[u]
    marks={}
    for k,group in enumerate(groups):
        ancestor=min(set.intersection(*(set(path(u)) for u in group)))
        marks.setdefault(ancestor,k)
    g=len(groups)
    events=defaultdict(list)
    counts=defaultdict(int)
    logterms=[]
    for u,p in enumerate(par):
        counts[time[u]]+=1 if u>=n else -1
        if u>=n:
            logterms.append(value(src,time[u])-value(dst,time[u]))
        if p==-1 or any(flag[v] for v in path(u)): continue
        label=next((marks[v] for v in path(p) if v in marks),g)
        bit=(state+sum(len(flips[v]) for v in path(p)))%2
        start=time[p]
        for end in flips[u]+[time[u]]:
            assert start<end
            events[start].append((2*label+bit,1))
            events[end].append((2*label+bit,-1))
            bit^=1
            start=end
    b=2*(g+1)
    mass=[0.]*b
    mass[2*g+state]=1.
    active=[0]*b
    saved={}
    total=1
    grid=sorted(set(x+probes+time)|events.keys())
    last=grid[0]
    for now in grid:
        rate=hazard(dst,last,now)
        if total>1:
            logterms.append(total*(total-1)//2*(hazard(src,last,now)-rate))
        visible=sum(active)
        if visible:
            alpha=-math.expm1(-visible*rate)
            mass=[p*(1-alpha)+alpha*k/visible for p,k in zip(mass,active)]
        if now in probes: saved[now]=mass
        for idx,change in events[now]: active[idx]+=change
        total+=counts[now]
        last=now
    assert total==0 and not any(active)
    return math.fsum(logterms),np.array([saved[t] for t in probes]).T

def generate(r,stream):
    it=ensemble(r)
    sizes,times,x,groups=next(it)
    d,n,g,t,m,f=sizes
    assert (len(groups),len(times),len(x))==(g,t,m)
    def line(seq): print(*seq,file=stream)
    for seq in (sizes,times,x): line(seq)
    for group in groups: line([len(group),*group])
    logs=[]; probs=[]
    for draw in it:
        kind,state,src,dst,par,date,flag,flips=draw
        line([kind,state,*src,*dst])
        for p,day,z,changes in zip(par,date,flag,flips):
            line([p,day,z,len(changes),*changes])
        ratio,joint=evaluate(n,times,x,groups,draw)
        logs.append(ratio)
        probs.append(joint)
    assert len(logs)==d
    return np.array(logs),np.array(probs),f

def score(logs,p,f,panel):
    d,b,t=p.shape
    w=np.exp(logs-logs.max())
    w/=w.sum()
    def mean(a): return np.einsum('i,i...->...',w,a)
    e=np.stack([p[:,:,h*t//3:(h+1)*t//3].mean(2) for h in range(3)],axis=2)
    z=e-mean(e)
    features=[e[:,::2]+e[:,1::2],p[:,1::2].sum(1),z*z,e[:,:,2]-e[:,:,0],
              z[:,:,0,None]*z[:,None,:,2]]
    out=[]
    for a in features:
        centered=a-mean(a)
        var=max(1e-15,mean(centered**2).sum())
        out.append(sum(k*np.square(centered[panel[:k]].mean(0)).sum()/var
                       for k in (f,2*f,4*f))/3)
    return np.array(out)
