import sys, pathlib, numpy as np
t=pathlib.Path('../../tasks')/pathlib.Path.cwd().name
sys.path.insert(0,str(t/'tests'))
from phantom import generate, CASES
from metrics import score
sys.path.insert(0,str(t/'environment'))
from Dicoms_to_vtk import registered
import Dicoms_to_vtk as driver
from background import eddy_current_correction
stats=[]
for i in range(len(CASES)):
    p,u=generate(i,[16931,i,0])
    assert np.array_equal(score(p,u,u),np.zeros(6))
    dx=p['spacing'][0]
    x,y=(np.indices(u.shape[:2])-10.5)*dx
    mask=np.hypot(x,y)<p['radius']
    pred=u.copy()
    pred[...,2][mask]+=2.
    err=score(p,u,pred)
    assert np.allclose(err[[0,1,2,5]], [2.,2*mask.sum()*dx**2/1000,2.,0.])
    assert (err[3:5]>0).all()
    for point,amp in [((0,0),1.),((10,10),np.nan),((10,10),3001.)]:
        pred=u.copy()
        pred[point]=amp
        try: score(p,u,pred)
        except ValueError: continue
        raise AssertionError('invariant accepted')
    # Check component transform against an independent inverse.
    m=p['magnitude'][0]
    v=p['raw'][0]
    v0=v.transpose(1,0,2,3,4)[:,::-1,...][...,[1,2,0]]*[1,-1,1]
    driver.eddy_current_correction=lambda vel,*args,**kw: vel
    v1,m1=registered(v,m,p['radius'],p['spacing'])
    assert np.array_equal(v0,v1) and np.array_equal(m1,m.transpose(1,0,2,3)[:,::-1])
    driver.eddy_current_correction=eddy_current_correction
    corr,_=registered(v,m,p['radius'],p['spacing'])
    change=np.mean(abs(corr-v1))
    q=u[mask][...,2].sum(0)*dx**2/1000
    stats.append([u[...,2].min(), u[...,2].max(), np.linalg.norm(u,axis=-1).max(),
                  q.min(),q.max(),np.max(np.ptp(q,axis=0))/q.max(),change])
print('Min, max over first scan of each regime')
print(np.min(stats,axis=0))
print(np.max(stats,axis=0))
