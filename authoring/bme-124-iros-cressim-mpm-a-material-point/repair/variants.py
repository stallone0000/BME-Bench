import numpy as np,sys,subprocess
from pathlib import Path
pool=Path('/study/pool')
def run(a,p):
    return np.fromstring(subprocess.check_output(['./solver'],input=a+' '.join(map(str,p)),text=True),sep=' ')
def fmt(v):return ' '.join('%.9g'%x for x in np.ravel(v))+'\n'
lo=np.array([1]*4+[.10]*2+[1.18]*2+[.025]*2)
hi=np.array([4]*4+[.72]*2+[1.98]*2+[.36]*2)
def assess(index,number):
    base=pool/str(index)
    d=np.load(base.with_suffix('.delta.npy'))
    p=np.load(base.with_suffix('.npy'))[:10]
    lines=base.with_suffix('.move').read_text().splitlines(True)
    n,m,T=map(int,lines[0].split()[:3])
    h=float(lines[0].split()[3])
    seed=index+1200*number
    rng=np.random.default_rng(300711+seed)
    lines[n+1]=fmt(rng.choice(n,m,replace=False))
    f=np.fromstring(''.join(lines[n+2:]),sep=' ').reshape(T,44)
    bodies=f[:,:26].reshape(T,2,13)
    # Independent replay rigs have different effective loads and actuation axes.
    for j in range(2):
        mass=rng.uniform(6,55)
        bodies[:,j,3]=mass
        bodies[:,j,4:7]=mass*h*h*rng.uniform(1,7,3)
        bodies[:,j,7:]*=rng.uniform(.28,1.,6)*rng.choice([-1,1],6)
    angle=rng.uniform(-1.2,1.2)
    R=np.array([[np.cos(angle),0,-np.sin(angle)],[0,1,0],[np.sin(angle),0,np.cos(angle)]])
    line=f[:,29:].reshape(T,5,3)
    center=bodies[:,1,None,:3]
    line[:]=(line-center)@R+center
    b=''.join(lines[:n+2])+fmt(f)
    pred=run(b,p+(hi-lo)*d)
    truth=run(b,p)
    def split(x):
        r=x[2:-12*n].reshape(-1,12+3*m)
        w=r[:,:12].reshape(-1,6)
        return w[:,:3],w[:,3:],r[:,12:],x[-12*n:].reshape(n,12)[:,3:]-np.eye(3).ravel()
    score=[np.sqrt(np.mean(u*u)) for u in (d[:6],d[6:])]+[np.linalg.norm(x-y)/np.linalg.norm(y) for x,y in zip(split(pred),split(truth))]
    if __name__=="__main__" and len(sys.argv)>2:
        (pool/f'{seed}.move').write_text(b)
        np.save(pool/f'{seed}.npy',np.r_[p,truth,run(b,(lo+hi)/2)])
    return [seed,*score]
if __name__=="__main__":
    for index in map(int,sys.argv[1].split(',')):
        if index>=1200: print(*assess(index%1200,index//1200),flush=True)
        else:
            for number in range(1,10):print(*assess(index,number),flush=True)
