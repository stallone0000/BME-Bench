from acquire import *
import engine
stats=[]
for i in range(36):
    raw,truth,meta=generate(i)
    s,r,t,p,d,e=truth
    assert np.max(abs(measure(raw,truth,(s,r,t),(s,r,p))))<1e-12
    assert len(e)==3*len(p)-6 and len(raw['F'])==2*len(p)-4
    assert np.allclose(points(raw['depth'],raw['K']),engine.prepare(raw)['cloud'])
    depth,tri,w=render(p,raw['F'],raw['K'])
    assert np.allclose(points(depth,raw['K']),np.einsum('ij,ijk->ik',w,p[tri]),rtol=0,atol=1e-9)
    assert np.all(raw['mask']<= (depth>0)) and np.all((raw['depth']>0)<=raw['mask'])
    stats.append(meta)
print('minima',np.min(stats,axis=0),'maxima',np.max(stats,axis=0))
for kind in ['nan','bad-index','poor-support','overscale','wrong-length']:
    packed=np.r_[1.,np.arange(800),np.ones(800),1.,np.zeros(28)]
    if kind=='nan': packed[-1]=np.nan
    if kind=='bad-index': packed[5]=-1
    if kind=='poor-support': packed[1:801]=0
    if kind=='overscale': packed[1601]=2.01
    if kind=='wrong-length': packed=packed[:-1]
    try: engine.replay(raw,packed)
    except ValueError: print('rejected',kind)
    else: raise AssertionError(kind)
