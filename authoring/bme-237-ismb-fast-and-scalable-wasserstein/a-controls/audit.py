"""Numerical and phantom checks beyond the scored tests, inside the image."""
import sys
sys.path[:0] = ['/workspace','/tests']
import numpy as np
import generator as ph
import grader
from panel.ot import Transport,likelihood,observe
from pathlib import Path
limits = {**ph.CEILINGS,'Pool':ph.POOL_CEILINGS}
text = Path('CONTRACT.md').read_text()
for key,values in limits.items():
    assert '|'+key+'|'+''.join(f'{v:.6f}|' for v in values) in text
rows = [ph.generate_plate(90900+i,r,G=6) for i,r in enumerate(ph.REGIMES)]
for plate in rows:
    geom = plate['geom']
    assert abs(np.linalg.norm(geom.direction,axis=-1)-1).max()<1e-12
    errs,viols = grader.score_and_check_plate(plate['s_end'],plate)
    assert not errs.any() and max(viols.values())<1e-10
    for p in plate['packets']:
        assert (p['reference'].sum(-1)>0).all() and (p['counts'].sum(-1)>0).all()
        assert abs(p['mix'].sum(-1)-1).max()<1e-10
        assert (np.diff(p['edge'],axis=-1)>0).all()
    print(plate['regime'],'truth',errs.max(),viols)
pl=rows[-1]
pkt=pl['packets'][0]
m=Transport(pkt)
for packet in pl['packets']:
    m.fit_distance_function(packet)
rng=np.random.default_rng(1871)
drift=rng.normal(size=(6,5))*[.12,.09,.3,.2,.1]
step=rng.uniform(0,2,(6,5,40))
raw,_,_=observe(step,m.basis,m.optics,drift)
w=np.exp(drift[:,2:] @ m.basis[:,1:4].T)
w/=w.sum(1,keepdims=True)
inv=m.order.argsort(1)
w=np.take_along_axis(w,inv,1)
source=np.zeros((6,9,40))
source[:,::2]=np.take_along_axis(step,inv[:,None],axis=2)
ref=ph.compute_P_all(source,m.score,pl['rx_b'],pl['rv'],pkt['sigma'],pkt['edge']-drift[:,:2,None],pkt['mix'],w)
delta=np.max(abs(ref-np.einsum('wd,gdpc->gwpc',pkt['mix'],raw)))
print('independent marginal probability error',delta)
assert delta<1e-12 and abs(raw.sum(-1)-1).max()<1e-12
theta=m.params+rng.normal(size=m.params.shape)*.014
def calc(x):
    return likelihood(x,m.basis,m.history,m.optics,1e-16)
loss,h,score=calc(theta)
errors=[]
for _ in range(12):
    d=rng.normal(size=theta.shape)
    step=2e-6
    numerical=(calc(theta+step*d)[0]-calc(theta-step*d)[0])/(2*step)
    analytic=-(score[...,0]*d.reshape(3,-1)).sum(1)
    errors.extend(abs(numerical-analytic)/np.maximum(1.,abs(analytic)))
print('joint directional score max relative error',max(errors))
assert max(errors)<1e-5
print('all audit checks passed')
