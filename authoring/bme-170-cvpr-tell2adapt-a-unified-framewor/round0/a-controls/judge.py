import sys,time,hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from phantom import REGIMES, phantom, reference, interp
assert hashlib.sha256(Path("/workspace/component.py").read_bytes()[:11424]).hexdigest()=="dd0cc9cf6f6fcda6a45626b0c6050a404075fd81e2e591b2d9c3d4b17ab37641"
assert hashlib.sha256(Path("/workspace/cine.py").read_bytes()).hexdigest()=="10278dd6b9b8f87d7d07fee82e119715e492bdd993ebc2928263173bc871111f"
assert hashlib.sha256(Path("/workspace/cardiac.json").read_bytes()).hexdigest()=="93b2031a5fbcf52d230dd884c766be60dd149582ad816acc2452dc195a3678ac"
from cine import reconstruct
from limits import POOL, MAXIMUM

def check(centers,radii,truth,spacing,dt,shape):
    target=reference(truth,centers)
    r,e=radii.transpose(1,0,2)
    if not (np.all(r>=3) and np.all(e<=33) and np.all(e-r>=1.5)
            and np.max(abs(np.roll(radii,-1,2)-radii))<=4
            and np.all(e.max(axis=1)<=np.minimum(centers, np.array(shape)-1-centers).min(axis=1))):
        raise ValueError('unsafe envelope')
    # Concentric radial bands are sampled at actual pixel centers.
    y,x=np.indices((69,69))-34
    dice,dist=[],[]
    for c,p,g in zip(centers,radii,target):
        yy,xx=y+np.rint(c[0])-c[0],x+np.rint(c[1])-c[1]
        a=np.arctan2(yy,xx)
        d=np.hypot(yy,xx)
        def masks(pair):
            b=d<interp(pair[0],a)
            return b,(d<interp(pair[1],a))&~b
        row=[]
        for i,(b,h) in enumerate(zip(masks(p),masks(g))):
            if not b.any() or not h.any(): raise ValueError("empty mask")
            row.append(np.count_nonzero(b^h)/(b.sum()+h.sum()))
            if i==1:
                bp=b^binary_erosion(b,np.ones((3,3)))
                hp=h^binary_erosion(h,np.ones((3,3)))
                dist.append(spacing*(distance_transform_edt(~bp)[hp].sum()+
                                     distance_transform_edt(~hp)[bp].sum())/(bp.sum()+hp.sum()))
        dice.append(row)
    def rms(a): return np.sqrt(np.mean(a*a))
    A=np.pi*spacing**2*(r**2).mean(axis=1)
    G=np.pi*spacing**2*(target[:,0]**2).mean(axis=1)
    v=rms(np.roll(A-G,-1)-(A-G))/(G.mean()*dt)
    w=spacing*rms(((e-r)-(target[:,1]-target[:,0])).reshape(-1,12).mean(axis=1))
    return np.array([*np.mean(dice,axis=0),np.mean(dist),v,w])

def evaluate(seed,n):
    assert n==36 and len(REGIMES)==12
    start=time.monotonic()
    scores=[]; failures=0; digest=hashlib.sha256()
    for i,name in enumerate(REGIMES):
        rows=[]
        for j in range(2*n if name=='slow_flow' else n):
            data,truth=phantom(name,np.random.SeedSequence([seed,i,j]))
            try:
                c,p=reconstruct(*data)
                scores1=check(c,p,truth,*data[-2:],data[0].shape[1:])
            except Exception as exc:
                print(name,j,type(exc).__name__,str(exc),flush=True)
                failures+=1
                if isinstance(exc,NotImplementedError): return 0
                continue
            digest.update(c.tobytes()+p.tobytes())
            rows.append(scores1)
        if not rows:continue
        row=np.mean(rows,axis=0)
        scores.append(row)
        print(name,*np.round(row,7),flush=True)
    if not scores:return 0
    scores=np.array(scores)
    pooled=np.mean(scores,axis=0)
    print('POOL',*pooled)
    print('MAX',*scores.max(0))
    print('failed by axis',*(scores>MAXIMUM).sum(0),'failed cases',failures)
    print('digest',digest.hexdigest(),'seconds',round(time.monotonic()-start,3))
    return int(not failures and np.all(pooled<=POOL) and np.all(scores<=MAXIMUM))

if __name__=='__main__':
    print('reward',float(evaluate(int(sys.argv[1]),int(sys.argv[2]))))
