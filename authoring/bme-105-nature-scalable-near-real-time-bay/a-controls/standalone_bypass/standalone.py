import sys
from bisect import bisect_left
from math import exp,expm1
import numpy as np
class Curve:
    def __init__(self, x, y, mode):
        self.x, self.y, self.mode = x, y, mode

    def value(self, t):
        j = bisect_left(self.x,t)
        if j == len(self.x):
            return self.y[-1]
        if not j or self.mode == 1:
            return self.y[j]
        return self.y[j-1]+(self.y[j]-self.y[j-1])*(t-self.x[j-1])/(self.x[j]-self.x[j-1])

    def area(self, a, b):  # one segment, inverse population
        if self.mode == 1:
            return (b-a)*exp(-self.value(b))
        ya, yb = self.value(a), self.value(b)
        return (b-a)*exp(-ya)*(expm1(ya-yb)/(ya-yb) if ya != yb else 1.)

def truth(times,parents,children,states,flips,blank,groups,src,dst,probes):
    # Descendant sets give the first common ancestor without a path traversal.
    desc, marks = [], {}
    for i,ch in enumerate(children):
        desc.append({i} if not ch else desc[ch[0]] | desc[ch[1]])
    for j,g in enumerate(groups):
        marks.setdefault(next(i for i,d in enumerate(desc) if set(g)<=d),j)
    k = len(groups)
    changes = {}
    def add(t,b,n):
        changes.setdefault(t,[]).append((b,n))
    for i,p in enumerate(parents[:-1]):
        if blank[i]:
            continue
        anc = p
        while anc>=0 and anc not in marks:
            anc = parents[anc]
        b = 2*marks.get(anc,k)+states[p]
        add(times[p],b,1)
        for t in flips[i]:
            add(t,b,-1)
            b ^= 1
            add(t,b,1)
        add(times[i],b,-1)
    # Sweep a union grid. Full genealogy and informative genealogy have separate counts.
    grid = sorted(set(times+probes+src.x).union(changes))
    delta = {}
    ll = 0.
    for t,ch in zip(times,children):
        delta[t] = delta.get(t,0)+(1 if ch else -1)
        if ch:
            ll += src.value(t)-dst.value(t)
    b = 2*(k+1)
    u = np.zeros(b)
    u[2*k+states[-1]] = 1.
    hits = np.zeros(b)
    out = {}
    total,full = 0,1
    last = grid[0]
    for t in grid:
        a = dst.area(last,t)
        if full>1:
            ll += full*(full-1)*.5*(src.area(last,t)-a)
        if total:
            u = exp(-total*a)*u + (-expm1(-total*a)/total)*hits
        if t in probes:
            out[t] = u
        full += delta.get(t,0)
        for j,d in changes.get(t,()):
            hits[j] += d
            total += d
        last = t
    assert full == 0 and total == 0 and not hits.any()
    return ll,np.stack([out[t] for t in probes],axis=1)

n,tips,k,t,m,f=map(int,input().split())
probes=list(map(float,input().split()))
x=list(map(float,input().split()))
groups=[list(map(int,input().split()))[1:] for _ in range(k)]
curves=[]
logs=[]
for d in range(n):
    mode,root=map(int,input().split())
    src,dst=[Curve(x,list(map(float,input().split())),mode) for j in range(2)]
    nodes=2*tips-1
    children=[[] for i in range(nodes)]
    times,parents,blank,flips=[],[],[],[]
    for i in range(nodes):
        p,time,miss,num,*bits=input().split()
        parents.append(int(p))
        if int(p)>=0: children[int(p)].append(i)
        times.append(float(time))
        blank.append(int(miss))
        flips.append(list(map(float,bits)))
    states=[root]*nodes
    for i in reversed(range(nodes-1)):
        states[i]=states[parents[i]]^(len(flips[i])%2)
        blank[i] |= blank[parents[i]]
    ll,c=truth(times,parents,children,states,flips,blank,groups,src,dst,probes)
    print(ll,*c.flatten())
    curves.append(c.flatten())
    logs.append(ll)
w=np.exp(logs)
z=curves-np.average(curves,axis=0,weights=w)
order=[]
u=0
for j in range(f*4):
    error=((u+z)**2).sum(axis=1)
    error[order]=np.inf
    i=error.argmin()
    order.append(i)
    u=u+z[i]
print(*order)
print(*(1/k for k in (f,2*f,4*f) for _ in range(k)))
