import sys
sys.path.insert(0,'/tests')
import engine
from acquisitions import build
import numpy as np
from metrics import measure
bounds=[]
for i in range(12):
    for j in range(3):
        raw,truth=build(i,j)
        r,t,p,s,d=truth
        assert len(raw['sample'])==800
        assert len(raw['F'])==2*len(p)-4
        assert np.isfinite(raw['depth']).all()
        frame=engine.prepare(raw)
        rows,cols=np.nonzero(raw['depth'])
        h=frame['cloud']@raw['K'].T
        assert np.max(abs(h[:,:2]/h[:,2,None]-np.c_[cols,rows]))<1e-10
        m=measure(raw,truth,((s,r,t),(s,r,p)))
        g=[p[:,2].min()]
        assert max(m)<1e-12
        bounds.append([len(rows),len(rows)/(d>0).sum(),s,*g])
        if i==0 and j==0:
            init=(1.,np.eye(3),np.zeros(3))
            for values in [[np.nan,np.zeros(3),np.zeros(3),np.zeros(6),np.zeros(16)],
                           [1.,np.zeros(3),np.zeros(3),np.zeros(6),np.zeros(15)],
                           [1.,np.zeros(3),np.zeros(3),np.zeros(6),np.full(16,5.)]]:
                try: engine.reconstruct(frame,init,values)
                except ValueError: pass
                else: raise AssertionError('invalid state accepted')
print('36 geometry, perfect score, intrinsic roundtrip and safety checks passed. 3 invalid state checks passed.')
print('count, observed/clean, scale, min z')
print(np.min(bounds,axis=0))
print(np.max(bounds,axis=0))
