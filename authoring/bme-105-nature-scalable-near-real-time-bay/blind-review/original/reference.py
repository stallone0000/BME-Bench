import bisect, math
from collections import defaultdict
import numpy as np

def evaluate(groups,probes,x,kind,state,src,dst,nodes):
    def value(t,y):
        j=bisect.bisect_left(x,t)
        if j==len(x): return y[-1]
        if not j or kind==1: return y[j]
        return y[j-1]+(y[j]-y[j-1])*(t-x[j-1])/(x[j]-x[j-1])
    # Knots are always sweep boundaries.
    def exposure(a,b,y):
        end=value(b,y)
        diff=0 if kind==1 else end-value(a,y)
        return (b-a)*math.exp(-end)*(math.expm1(diff)/diff if diff else 1)
    n=(len(nodes)+1)//2
    marks={}
    def path(i):
        while i!=-1:
            yield i
            i=nodes[i][0]
    for label,g in enumerate(groups):
        marks.setdefault(min(set.intersection(*(set(path(i)) for i in g))),label)
    G=len(groups)
    changes=defaultdict(list)
    density=defaultdict(int)
    log_terms=[]
    bits={}
    for i in reversed(range(len(nodes))):
        p,t,missing,flips=nodes[i]
        density[t]+=1 if i>=n else -1
        if i>=n: log_terms.append(value(t,src)-value(t,dst))
        if p==-1:
            bits[i]=state
            continue
        if missing or p not in bits: continue
        label=next((marks[j] for j in path(p) if j in marks),G)
        bit=bits[p]
        start=nodes[p][1]
        for end in flips+[t]:
            b=2*label+bit
            changes[start].append((b,1))
            changes[end].append((b,-1))
            start=end
            bit^=1
        bits[i]=bit^1
    dist=[0.]*(2*G+2)
    dist[2*G+state]=1.
    active=[0]*len(dist)
    k=1
    prev=None
    out={}
    for t in sorted(set(x+probes)|changes.keys()|density.keys()):
        if prev is not None:
            m=sum(active)
            if m or k>1: h=exposure(prev,t,dst)
            if k>1: log_terms.append(k*(k-1)/2*(exposure(prev,t,src)-h))
            if m:
                survive=math.exp(-m*h)
                dist=[p*survive+c*(1-survive)/m for p,c in zip(dist,active)]
        if t in probes: out[t]=dist
        for b,delta in changes[t]: active[b]+=delta
        k+=density[t]
        prev=t
    return math.fsum(log_terms), np.array([out[t] for t in probes]).T

LIMITS=np.array([[0.000759, 0.000541, 0.017468, 0.000574, 0.014036],
                 [0.000957, 0.002049, 0.021503, 0.001009, 0.020951],
                 [0.000357, 0.00097, 0.009065, 0.000227, 0.013953],
                 [0.000473, 0.001058, 0.013263, 0.000138, 0.009677],
                 [0.000979, 0.002028, 0.025625, 0.00105, 0.051694],
                 [0.000499, 0.001045, 0.012637, 0.000385, 0.014109]])

def score(logs,P,ids,mass):
    F=len(ids)//4
    D,B,T=P.shape
    weights=np.exp(logs-max(logs))
    weights/=weights.sum()
    E=np.stack([P[:,:,h*T//3:(h+1)*T//3].mean(2) for h in range(3)],2)
    C=E-(weights@E.reshape(D,-1)).reshape(B,3)
    def penalty(X):
        A=X.reshape(D,-1)
        residual=A-weights@A
        V=max(1e-15,weights@(residual**2).sum(1))
        return np.mean([k*((mass[k-F:2*k-F]@A[ids[:k]]-weights@A)**2).sum()/V
                        for k in (len(ids)//4,len(ids)//2,len(ids))])
    return np.array(list(map(penalty,[E[:,::2]+E[:,1::2],P[:,1::2].sum(1),
        C*C,E[:,:,2]-E[:,:,0],C[:,:,0,None]*C[:,None,:,2]])))
