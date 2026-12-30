import sys
sys.path[:0] = ['/control/strong','/tests']
import numpy as np
import alignment
from phantom import session, B
from types import SimpleNamespace

rng = np.random.default_rng(713)
errors = []
def inspect(fun,x,**kwargs):
    x = x+rng.normal(size=x.size)*.05
    y,g = fun(x)
    for lo,hi in [(0,8192),(8192,8552),(8552,x.size-40),(x.size-40,x.size-20),(x.size-20,x.size)]:
        if hi<=lo or lo<8552 and hi>8552: continue
        direction = np.zeros_like(g)
        direction[lo:hi]=rng.normal(size=hi-lo)
        direction /= np.linalg.norm(direction)
        h=1e-4
        fd = (fun(x+h*direction)[0]-fun(x-h*direction)[0])/(2*h)
        errors.append(abs(fd-g@direction)/max(1,abs(fd)))
    return SimpleNamespace(x=x)
alignment.minimize=inspect
stream = alignment.Stream()
for j,(p,X,G) in enumerate(session(1,0)):
    stream.step(p)
    if j==1: break
print('gradient checks',len(errors),'worst error',max(errors))
assert max(errors)<1e-5
rows = []
for f in range(1,7):
    for s in range(2):
        for p,X,G in session(f,s):
            m = p['modes']
            assert np.max(abs(m.T@m-np.eye(8)))<1e-12
            assert np.max(abs(X-m@(m.T@X)))<1e-12
            assert np.max(abs(alignment.project(X)-X))<1e-12
            assert np.max(abs(G-G@np.linalg.pinv(B)@B))<1e-12
            u=~p['valid']
            assert np.all(p['y'][u]==0) and np.mean(X[u]**2)>0
            rows.append([abs(X).max(),G.min(),G.max(),u.mean(),u.all(0).sum()])
print('peak X, min G, max G, missing fraction, whole missing instants')
print(np.min(rows,axis=0),np.max(rows,axis=0))
