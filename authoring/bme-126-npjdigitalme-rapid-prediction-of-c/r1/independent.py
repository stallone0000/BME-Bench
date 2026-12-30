"""Review a complete trace per dev heart with independent geometry and path sums."""
from heapq import heappush,heappop
import numpy as np
from phantom import heart,REGIMES,COUNT
from integral_transform import project

def simulate(c,f,d,g,j,k,calibration):
    x = c['xyz']
    a,b = c['edges'].T
    def length(pair):
        i,t = pair
        L = np.linalg.cholesky(np.eye(3)-.8*c['moment'][i])
        return np.linalg.norm(np.einsum('bi,bij->bj',x[t]-x[i],L),axis=1)
    slow = c['fractions']@np.sqrt(1/d)
    base = (length((a,b))*slow[a]+length((b,a))*slow[b])/1.5
    adjacent = [[] for _ in x]
    for e,(u,v) in enumerate(c['edges']):
        adjacent[u].append((v,e))
        adjacent[v].append((u,e))

    def arrive(load,queue):
        w = base*(2+load[a]+load[b])*.5
        field = np.full(len(x),np.inf)
        for t,i in queue:
            field[i] = t
        while queue:
            t,i = heappop(queue)
            if t>field[i]:
                continue
            for v,e in adjacent[i]:
                ending=t+w[e]
                if ending<field[v]:
                    field[v] = ending
                    heappush(queue,(ending,v))
        return field

    memory = np.zeros(len(x))
    field = arrive(memory,[(6.,c['probes'][1] if calibration else f)])
    out = []
    for step,dt in enumerate(c['gaps'] if calibration else c['cycle']):
        memory = .45*memory+.275*(1+np.tanh((c['apd']+field-dt)/48))
        if calibration:
            queue=[(6.,c['train'][step])]
        else:
            queue=[(6.,f),(6.+c['delay'][j]*(.2 if c['modes'][k,step] else 1.),c['leads'][j])]
        field = arrive(memory*(c['fractions']@g),queue)
        out.append(field)
    return np.array(out)

errors = []
for n in range(4*COUNT):
    c,truth = heart(list(REGIMES)[n//COUNT],176150+n,project)
    f,d,_,_,g,_,_,cal,(_,maps,risks) = truth
    j,k = np.unravel_index(risks.argmin(),risks.shape)
    pred = simulate(c,f,d,g,j,k,False)
    peak = pred.max(1)
    errors.append([np.max(abs(cal-simulate(c,f,d,g,j,k,True))),
                   np.max(abs(pred.mean(0)-maps[j,k])),
                   abs(.6*peak.mean()+.4*peak.max()-risks[j,k])])
print('maximum errors, calibration fields / selected train fields / selected risk',np.max(errors,0))
assert np.max(errors)<1e-9
