"""Synthetic serially sampled neutral cell genealogies and an independent evaluator."""
from bisect import bisect_left
from math import exp, expm1, log, log1p, inf, sin
from random import Random
import numpy as np

# size, number of tip sets, collection pattern, demographic profile, level, dropout,
# transition intensity, within-family affinity, grid interpolation, correction amplitude
REGIMES = [
 (64,5,0,[0,.5,1,1.6,2,2.3],22,.05,.010,.94,2,.062),
 (80,6,1,[2,1.8,.9,0,-.6,-1],49,.12,.013,.89,2,.073),
 (72,5,2,[1,1,-1.4,-1.3,1,1],55,.26,.019,.92,1,.085),
 (96,7,3,[-1,1.4,-1,1.6,-1,1],50,.17,.022,.96,2,.095),
 (64,6,4,[.2,-1.2,-1.2,1.5,1.5,0],32,.34,.030,.85,1,.105),
 (80,5,2,[1,.8,.7,.5,0,-.8],105,.09,.005,.98,2,.083),
 (96,7,0,[-1,-1,-.2,1,2,2.4],15,.23,.032,.95,1,.091),
 (72,6,3,[1,-1.4,1.5,-1.3,1.7,-1],45,.12,.007,.79,2,.105),
 (64,5,1,[0,2,2,-1,-1,2],28,.30,.016,.97,1,.082),
 (80,7,4,[2.5,1.7,.3,-.4,-.5,-.6],72,.15,.009,.83,2,.066),
 (96,6,1,[.4,-.7,.5,-.7,.5,-.7],23,.24,.020,.90,1,.114),
 (96,7,2,[-.2,-.2,-1.4,2,1.2,1.1],64,.20,.014,.93,2,.082),
]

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

    def earlier(self, t, lower, z):
        rate = exp(-self.value(t))
        slope = (self.value(t)-self.value(lower))/(t-lower) if self.mode == 2 and lower != -inf else 0.
        if abs(slope) < 1e-13:
            return t-z/rate
        return t-log1p(slope*z/rate)/slope

def genealogy(r, dates, pop, affinity, families):
    n = len(dates)
    times, family = dates.copy(), families.copy()
    parents, children = [-1]*(2*n-1), [[] for _ in range(n)]
    todo = sorted(range(n),key=times.__getitem__)
    active = []
    t = dates[todo[-1]]
    while todo or len(active)>1:
        while todo and times[todo[-1]] == t:
            active.append(todo.pop())
        k = len(active)
        if k < 2:
            if not todo:
                break
            t = times[todo[-1]]
            continue
        z = r.expovariate(k*(k-1)/2)
        j = bisect_left(pop.x,t)
        lo = max(times[todo[-1]] if todo else -inf, pop.x[j-1] if j else -inf)
        if lo != -inf and z >= pop.area(lo,t):
            t = lo
            continue
        t = pop.earlier(t,lo,z)
        a = active.pop(r.randrange(k))
        near = [b for b in active if family[b] == family[a]]
        b = r.choice(near if near and r.random()<affinity else active)
        active.remove(b)
        parents[a] = parents[b] = len(times)
        active.append(len(times))
        family.append(r.choice([family[a],family[b]]))
        children.append([a,b])
        times.append(t)
    return times,parents,children

def histories(r,times,parents,children,obs,mu):
    # Sample latent binary states and conditioned switch times for the same observed tips.
    m = len(times)
    like = [(1.,1.) if a<0 else (float(a==0),float(a==1)) for a in obs]
    blank = [a<0 for a in obs]
    def propagated(j):
        q = -.5*expm1(-2*mu*(times[j]-times[parents[j]]))
        a,b = like[j]
        return (a*(1-q)+b*q,b*(1-q)+a*q)
    for a,b in children[len(obs):]:
        blank.append(blank[a] and blank[b])
        l,h = propagated(a)
        u,v = propagated(b)
        like.append((l*u,h*v))
    states = [0]*m
    states[-1] = int(r.random()*sum(like[-1])<like[-1][1])
    flips = [[] for _ in times]
    for i in reversed(range(m-1)):
        if blank[i]:
            continue
        p = parents[i]
        dt = times[i]-times[p]
        q = -.5*expm1(-2*mu*dt)
        w = like[i][1]*(1-q if states[p] else q)
        states[i] = int(r.random()*propagated(i)[states[p]]<w)
        count = states[i]^states[p]
        term = 1.
        cdf = [term]
        while term>1e-14*cdf[-1]:
            term *= (mu*dt)**2/((count+1)*(count+2))
            cdf.append(cdf[-1]+term)
            count += 2
        num = (states[i]^states[p])+2*bisect_left(cdf,r.random()*cdf[-1])
        flips[i] = sorted(times[p]+dt*r.random() for _ in range(num))
    return states,flips,blank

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

def case(index):
    n,k,pattern,profile,base,missing,mu,affinity,mode,shift = REGIMES[index]
    r = Random(337919+index*10007)
    count,first = 192,8
    x = [-75.,0.,18.,49.,73.,100.]
    probes = sorted([-60.,-30.,-12.,0.,18.,49.,73.,100.,106.]+[round(r.uniform(-8,102),2) for _ in range(32)])
    families = [i%k for i in range(n)]
    obs = [-1 if r.random()<missing else (f%2)^int(r.random()<.15) for f in families]
    def date(f):
        if pattern==0: return round(100*r.random()**.42,2)
        if pattern==1: return float(r.choice([10,18,33,73,100]))
        if pattern==2: return round(r.choice([10,84])+r.random()*16,2)
        if pattern==3: return round(100*r.random(),2)
        return round(70*f/(k-1)+30*r.random(),2)
    dates = [date(f) for f in families]
    groups = [[f,f+k,f+2*k] for f in range(k-1)]+[[0,k]]
    data = []
    def emit(*args):
        data.append(' '.join(map(str,args)))
    emit(count,n,k,len(probes),len(x),first)
    emit(*probes)
    emit(*x)
    for g in groups:
        emit(len(g),*g)
    logs,curves = [],[]
    for d in range(count):
        offset = r.gauss(0,.23)
        y = [log(base)+a+offset+r.gauss(0,.18) for a in profile]
        y2 = [a+shift*sin(1.4*j+index) for j,a in enumerate(y)]
        src,dst = Curve(x,y,mode),Curve(x,y2,mode)
        times,parents,children = genealogy(r,dates,src,affinity,families)
        states,flips,blank = histories(r,times,parents,children,obs,mu)
        ll,joint = truth(times,parents,children,states,flips,blank,groups,src,dst,probes)
        logs.append(ll)
        curves.append(joint)
        emit(mode,states[-1])
        emit(*y)
        emit(*y2)
        for i,p in enumerate(parents):
            emit(p,times[i],int(blank[i] and not blank[p]),len(flips[i]),*flips[i])
    return ('\n'.join(data)+'\n').encode(),np.array(logs),np.array(curves),first
