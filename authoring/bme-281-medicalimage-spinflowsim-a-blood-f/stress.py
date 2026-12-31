import hashlib, os, resource, subprocess, sys, tempfile, time, types
from pathlib import Path
import numpy as np
sys.path.insert(0, '/tests')
from phantom import bank, sample, REGIMES, V,T,N,K

HASH = '6e6b47c3f15258e1c701d1327901a69c01b66a0291f2c672a1276f25ad746ca5'
POOL = np.array([.001075,.00605,.308,.531,.00717,.00229])
WORST = np.array([.00147,.00896,.562,.850,.01045,.00316])

def metrics(out,truth,ref,props):
    f,d,w,g = out
    for a,low,high in [(f,0,.5),(d,.2,3),(w,0,1),(g,.45,1.55)]:
        if not (np.isfinite(a).all() and a.min()>=low and a.max()<=high):
            raise ValueError("physical range")
    mass = w.sum(-1)
    if abs(mass.sum(-1)-1).max()>1e-6 or np.ptp(mass,axis=1).max()>1e-6:
        raise ValueError("mass or anatomical continuity")
    F,D,W,G = truth
    dw = (w-W).reshape(V*T,-1)
    error = dw @ np.concatenate([props[:,:,[1,3]],ref[:,:,60:]],axis=-1).reshape(N*K,-1)
    return [abs(f-F).mean(),abs(d-D).mean(),abs(error[:,0]).mean(),
            abs(np.roll(error[:,1].reshape(V,T),-1,axis=1)-error[:,1].reshape(V,T)).mean(),
            abs(error[:,2:]).mean(),abs(g-G).mean()]

def main(folder,seed):
    source = Path('/workspace/syn.py').read_bytes().split(b'    # BEGIN EXTENSION')[0]
    if hashlib.sha256(source).hexdigest()!=HASH:
        raise ValueError("preserve the simulator")
    core = types.ModuleType('core')
    exec(source,core.__dict__)
    b,ref,props = bank(core,folder,seed)
    truth = []
    repeats = 3
    for i,r in enumerate(REGIMES*repeats):
        (y,x,sig),targets = sample(r,seed+500+i,b,ref)
        for key,value in [('x',x),('y'+str(i),y),('s'+str(i),sig)]:
            np.save(folder/(key+'.npy'),value)
        truth.append(targets)
    for file in folder.iterdir():
        file.chmod(0o444)
    folder.chmod(0o755)
    print('bank ready', round(time.monotonic()-start,2),flush=True)
    result = []
    rd,wr = os.pipe()
    args = [sys.executable,'-IB','/tests/worker.py',str(folder),str(len(truth)),str(wr)]
    proc = subprocess.Popen(args,pass_fds=(wr,),user=65534,group=65534,extra_groups=[])
    os.close(wr)
    try:
        with os.fdopen(rd,'rb') as pipe:
            def read(shape):
                count = 8*int(np.prod(shape))
                buf = pipe.read(count)
                if len(buf)!=count:
                    proc.wait(timeout=3)
                    raise ValueError('missing reconstruction')
                return np.frombuffer(buf,'<f8').reshape(shape)
            if not np.allclose(read(ref.shape),ref,rtol=0,atol=1e-7):
                raise ValueError('encoding')
            for i,target in enumerate(truth):
                out = [read(v.shape) for v in target]
                row = metrics(out,target,ref,props)
                result.append(row)
                if (i+1)%len(REGIMES)==0:
                    print('completed repeat',(i+1)//len(REGIMES),flush=True)
            if pipe.read(1) or proc.wait():
                raise ValueError("worker failure")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    result = np.mean(np.reshape(result,(repeats,len(REGIMES),6)),0)
    for r,row in zip(REGIMES,result):
        print(r[0],*('%.9g'%v for v in row))
    mean,peak = np.mean(result,0),np.max(result,0)
    for name,val in [('pooled',mean),('peak',peak)]:
        print(name,*('%.9g'%v for v in val))
    print('elapsed',time.monotonic()-start, 'rss KiB',*[resource.getrusage(c).ru_maxrss for c in (0,-1)])
    return (mean<=POOL).all() and (peak<=WORST).all()

start = time.monotonic()
with tempfile.TemporaryDirectory() as tmp:
    passed = main(Path(tmp), 315937582)
sys.exit(0 if passed else 1)
