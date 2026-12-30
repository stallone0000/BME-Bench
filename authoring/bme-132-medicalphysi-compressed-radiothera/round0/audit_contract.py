"""Independent numerical audit against the public definitions."""
import numpy as np
from engine.factors import split
from measures import score
from anatomy import phantom

for i in range(12):
    c,A=phantom(i,83321)
    S,H,W=split(A,c['threshold_perc'],c['rank'])
    B=S.toarray()+H@W
    x=np.random.default_rng(75+i).uniform(0,c['cap'],size=A.shape[1])
    R=c['rx']
    unit=R/c['fractions']
    d=A@x/unit
    e=B@x/unit
    diff=A-B
    b,h,w=c['shape']
    rows,cols=np.indices((h,w))
    y,z=2*rows/(h-1)-1,2*cols/(w-1)-1
    def sweep(mat):
        energy=0
        for panel in np.split(mat,b,axis=1):
            for p in [np.ones_like(z),np.exp(-1.8*(z**2+y**2)),z,y]:
                energy+=np.sum((panel@p.flatten())**2)/np.sum(p*p)
        return energy
    masks=[c['region']==k for k in range(4)]
    def adj(mat):
        energy=0
        for m in masks:
            v=c['cc'][m]
            probes=[v]+[v*(r-v@r/v.sum()) for r in c['xyz'][m].T]
            for p in probes:
                energy+=np.sum((p@mat[m,:])**2)/np.dot(p,p)
        return energy
    def viol(d):
        mx=max(d[m].max()-k/R for m,k in zip(masks,c['max_gy']))
        avg=max(np.average(d[m],weights=c['cc'][m])-k/R for m,k in zip(masks[1:],c['mean_gy']))
        return max(mx,avg,0)
    n=sum(weight*np.mean(d[m]**2) for m,weight in zip(masks[1:],[.4,.32,.28]))
    n+=2*sum(weight*np.mean(np.diff(x.reshape(c['shape'])/unit,axis=ax)**2) for ax,weight in [(1,.4),(2,.6)])
    expected=[np.sqrt(np.sum(diff**2)/np.sum(A**2)),np.sqrt(sweep(diff)/sweep(A)),np.sqrt(adj(diff)/adj(A)),np.sqrt(np.sum((e-d)**2)/np.sum(d**2)),np.sqrt(np.mean((d[masks[0]]-1)**2)),np.sqrt(n)]
    safety=[viol(e),viol(d),d[masks[0]].min(),np.mean(d[masks[0]]>=.9),e.min()]
    measurements,checks=score(c,A,S,H,W,x)
    np.testing.assert_allclose(measurements,expected,atol=1e-12,rtol=0)
    np.testing.assert_allclose(checks,safety,atol=1e-12,rtol=0)
print('Verified all metrics and safety quantities on 12 cases to 1e-12 absolute tolerance.')
