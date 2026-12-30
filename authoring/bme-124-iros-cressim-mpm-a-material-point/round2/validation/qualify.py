"""Estimate error propagation with known clocks and local forward sensitivities.
No submitted identification code or score logs used."""
import numpy as np, subprocess, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
pool=Path('/study/pool')
span=np.array([3]*4+[.62]*2+[.8]*2+[.335]*2)
def run(a,p):
    return np.fromstring(subprocess.check_output(['./solver'],input=a+' '.join(map(str,p)),text=True),sep=' ')
def residual(block,clock):
    # Generalized least squares with a common vector reliability per reading.
    w=np.ones(len(block))
    for _ in range(7):
        W=clock.T*w
        r=block.reshape(len(w),-1)
        e=(r-clock@np.linalg.solve(W@clock,W@r)).reshape(block.shape)
        if _<6:
            z=np.mean(e[:,:,0]**2,1)/2.89
            w=1/(1+z+.002*z*z)
    return (e*np.sqrt(w[:,None,None])).reshape(-1,11)
def assess(index):
    base=pool/str(index)
    lines=base.with_suffix('.fit').read_text().splitlines(True)
    a=''.join(lines[:-2])
    n,m,T=map(int,lines[0].split()[:3])
    sig=np.fromstring(lines[-2],sep=' ')
    z=np.fromstring(lines[-1],sep=' ').reshape(T,-1)
    z[z==-999]=np.nan
    for j in range(2):
        g=slice(j*6,j*6+6)
        z[:,g]=np.roll(z[:,g],-[ -2,1,0,2,-1][(index%12+3*j)%5],0)
    saved=np.load(base.with_suffix('.npy'))
    p=saved[:10]
    y=np.load(base.with_suffix('.clean.npy'))
    def trace(q):return run(a,q)[2:2+y.size].reshape(y.shape)
    d=np.zeros(10)
    for it in range(4):
        if it in (0,2):
            J=np.stack([(trace(p+span*(d+h))-y)/.0025 for h in np.eye(10)*.0025],axis=-1)
        X=np.concatenate([(z-y)[:,:,None],J],axis=-1)/sig[None,:,None]
        groups=[]
        for j in (0,6):
            b=X[:,j:j+6]
            ok=np.isfinite(b[:,0,0])
            groups.append(residual(b[ok],np.c_[np.ones(T),np.linspace(-1,1,T)][ok]))
        for b in X[:,12:].reshape(T,m,3,11):
            b=b[np.isfinite(b[:,0,0])]
            groups.append(residual(b,np.ones((len(b),1))))
        D=np.vstack(groups)
        d+=np.linalg.solve(D[:,1:].T@D[:,1:],D[:,1:].T@D[:,0])
        y=trace(p+span*d)
    np.save(base.with_suffix(".delta.npy"),d)
    b=base.with_suffix('.move').read_text()
    pred=run(b,p+span*d)
    truth=saved[10:10+len(pred)]
    def split(x):
        r=x[2:-12*n].reshape(-1,12+3*m)
        w=r[:,:12].reshape(-1,6)
        return w[:,:3],w[:,3:],r[:,12:],x[-12*n:].reshape(n,12)[:,3:]-np.eye(3).ravel()
    score=[np.sqrt(np.mean(u*u)) for u in (d[:6],d[6:])]+[np.linalg.norm(x-y)/np.linalg.norm(y) for x,y in zip(split(pred),split(truth))]
    return [index,*score]
with ThreadPoolExecutor(1) as executor:
    for row in executor.map(assess,range(int(sys.argv[1]),int(sys.argv[2]))):print(*row,flush=True)
