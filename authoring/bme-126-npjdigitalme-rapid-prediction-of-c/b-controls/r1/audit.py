from phantom import *
from scipy.sparse.csgraph import connected_components
rows=[]
for i in range(40):
    c,(focus,d,g,W,a,S,y)=generate(i)
    p=Tissue(c).set(d,g)
    assert connected_components(p.graph)[0]==1
    assert all(0 in valid for valid in p.valid)
    assert np.allclose(c['fractions'].sum(1),1) and np.allclose(np.trace(c['moment'],axis1=1,axis2=2),1)
    assert np.max(abs(S.sum(1)))<1e-7
    assert (np.diff(c['picks'],axis=2)>=0).all()
    assert all(v.dtype in [np.dtype('int64'),np.dtype('float64')] for v in c.values())
    root,risk,fields=p.plans(focus)
    rows.append([len(root),len(c['edges']),len(c['leads']),np.isfinite(risk).sum(),(risk.argmin(1)>0).sum(),(y==-1).sum(),(c['picks']<0).sum(),risk[:,0].min()-risk.min(),(risk[:,0].argmin()!=risk.min(1).argmin())])
r=np.array(rows)
print('N E L feasible optimized dropout negative standard_regret lead_changed')
print(r.min(0),r.max(0),r.sum(0),sep='\n')
