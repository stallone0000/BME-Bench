from pathlib import Path
import sys
sys.path[:0] = ['/workspace','/tests']
from phantom import *
from scipy.sparse.csgraph import connected_components
import heapq
from standalone import solve

def independent(c, f, d, lead):
    # Multi-source propagation with direct per-segment tensor norms.
    i,j=c['edges'].T
    v=c['xyz'][j]-c['xyz'][i]
    term = np.zeros(len(v))
    for h in (i,j):
        metric = np.eye(3)-.8*c['moment'][h]
        projected = np.einsum('bi,bij->bj', v, np.linalg.cholesky(metric))
        term += np.linalg.norm(projected,axis=1)*(c['fractions'][h] @ (1/np.sqrt(d)))/1.5
    adj=[[] for _ in c['xyz']]
    for a,b,cost in zip(i,j,term):
        adj[a].append((b,cost))
        adj[b].append((a,cost))
    queue = [(6.,f),(6.+c['delay'][lead],c['leads'][lead])]
    t=np.full(len(adj),np.inf)
    while queue:
        arrival,node=heapq.heappop(queue)
        if arrival<t[node]:
            t[node]=arrival
            for j,w in adj[node]:
                if arrival+w<t[j]:
                    heapq.heappush(queue,(arrival+w,j))
    return t

for i in range(12):
    for j in range(2):
        c,(f,d,B,t,y)=make(i,j)
        n,e,F,m=len(c['xyz']),len(B),len(c['foci']),len(c['contacts'])
        assert np.isfinite(t).all() and 500<=n<=2000 and 4000<=e<=20000 and 80<=m<=240 and 50<=F<=300
        assert np.allclose(c['fractions'].sum(1),1) and np.allclose(c['moment'].trace(axis1=1,axis2=2),1)
        assert np.all((d>=.1)&(d<=2)) and f in c['foci'] and not set(c['foci']).intersection(c['leads'])
        assert not np.any(np.diff(c['picks'],axis=-1)<=0)
        assert np.all(t[1:]<=t[0]) and np.all(t>=6) and t[0,f]==6.
        k=(i+12*j)%len(c['leads'])
        err=np.max(abs(independent(c,f,d,k)-t[k+1]))
        assert err<1e-9
        print(i,j,n,e,F,m,d.min(),d.max(),t[0].max(),t[1:].max(1).min(),err)
out=solve(c)
assert np.allclose(out['maps'],simulate(c,B,out['d'],out['focus']))
print("Independent field, physical bounds and standalone control checks passed")
