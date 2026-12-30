import hashlib, json, sys, time, resource
from pathlib import Path
import numpy as np
from phantom import REGIMES, phantom, reference, interp
from limits import POOL, MAXIMUM
assert hashlib.sha256(Path("/workspace/component.py").read_bytes()[:11424]).hexdigest()=="dd0cc9cf6f6fcda6a45626b0c6050a404075fd81e2e591b2d9c3d4b17ab37641"
assert hashlib.sha256(Path("/workspace/cine.py").read_bytes()).hexdigest()=="d7748552b37e8af6bc229261ea504cb09bf9e369915f500a41233482f1f9f927"
assert hashlib.sha256(Path("/workspace/cardiac.json").read_bytes()).hexdigest()=="93b2031a5fbcf52d230dd884c766be60dd149582ad816acc2452dc195a3678ac"
from cine import reconstruct

def geometry(p,c,shape):
    r,e=p.transpose(1,0,2)
    return bool(np.all(r>=3) and np.all(e<=33) and np.all(e-r>=1.5)
            and np.max(abs(np.roll(p,-1,2)-p))<=4
            and np.all(e.max(axis=1)<=np.minimum(c, np.array(shape)-1-c).min(axis=1)))

def volumes(p,s,h):
    a=(np.pi*s*s*(p**2).mean(-1)).reshape(3,-1,2)
    return (a.sum(0)*h[:,None]).T

def drift(p,s,h):
    lv,total=volumes(p,s,h)
    return np.max(abs((total-lv)/(total-lv).mean()-1))

def metrics(p,g,c,s,dt,h):
    y,x=np.indices((69,69))-34
    dice=[]
    for center,pair,truth in zip(c,p,g):
        yy,xx=y+np.rint(center[0])-center[0],x+np.rint(center[1])-center[1]
        a=np.arctan2(yy,xx)
        d=np.hypot(yy,xx)
        def masks(r):
            b=d<interp(r[0],a)
            return b,(d<interp(r[1],a))&~b
        row=[]
        for b,w in zip(masks(pair),masks(truth)):
            if not b.any() or not w.any(): raise ValueError("empty mask")
            row.append(np.count_nonzero(b^w)/(b.sum()+w.sum()))
        dice.append(row)
    def rms(a): return np.sqrt(np.mean(a*a))
    V=volumes(g,s,h)[0]
    err=volumes(p,s,h)[0]-V
    v=rms(np.roll(err,-1)-err)/(V.mean()*dt)
    diff=(p-g).reshape(3,-1,2,6,12).mean(axis=-1)*s
    w=rms(diff[:,:,1]-diff[:,:,0])
    taper=rms(np.diff(diff,axis=0)/h[None,:,None,None])
    return np.array([*np.mean(dice,axis=0),v,w,taper])

def evaluate(control,seed,n):
    start=time.monotonic()
    scores=[]; bad=[]; digest=hashlib.sha256(); failures={}; worst=0.; truth_drift=0.
    for i,name in enumerate(REGIMES):
        rows=[]; errors=[]
        for j in range(n):
            data,truth=phantom(name,np.random.SeedSequence([seed,i,j]))
            for x in data:
                if isinstance(x,np.ndarray): x.flags.writeable=False
            s,dt,mix,h=data[3:]
            shape=data[0].shape[1:]
            try:
                c,p=reconstruct(*data)
                g=reference(truth,c)
            except NotImplementedError:
                print('unimplemented entry point');return 0
            except Exception as exc:
                if not errors: print(name,j,type(exc).__name__,str(exc),flush=True)
                errors.append(type(exc).__name__+': '+str(exc))
                continue
            assert geometry(g,c,shape), (i,j,g.min(),g.max())
            truth_drift=max(truth_drift,drift(g,s,h))
            assert truth_drift<.001
            if not geometry(p,c,shape): errors.append('geometry')
            d=drift(p,s,h)
            worst=max(worst,d)
            if d>.001: errors.append('mass')
            digest.update(c.tobytes()+p.tobytes())
            rows.append(metrics(p,g,c,s,dt,h))
        failures[name]={e:errors.count(e) for e in set(errors)}
        if not rows: bad.append(name);continue
        row=np.mean(rows,axis=0)
        scores.append(row)
        if errors or np.any(row>MAXIMUM): bad.append(name)
        print(name,*row,failures[name],flush=True)
    if not scores:return 0
    scores=np.array(scores)
    pooled=np.mean(scores,axis=0)
    print('POOL',*pooled)
    print('MAX',*scores.max(0))
    print('failed by axis',*(scores>MAXIMUM).sum(0),'failed regimes',len(bad))
    print('max wall volume deviation, prediction and truth',worst,truth_drift)
    print('digest',digest.hexdigest(),'seconds',round(time.monotonic()-start,3),
          'RSS MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
          'cgroup MiB',int(Path('/sys/fs/cgroup/memory.peak').read_text())/2**20)
    return int(not bad and np.all(pooled<=POOL))

if __name__=='__main__':
    print('reward',float(evaluate(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))))
