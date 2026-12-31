import sys, subprocess, pickle, hashlib
from pathlib import Path
import numpy as np
from phantom import session, PROFILES

here = Path(__file__).resolve().parent
ws = Path('/workspace')
sys.path.insert(0,str(ws))
# The scoring process uses only the fixed original display and inlet implementation.
src, boundary, _ = (ws/'speller.py').read_bytes().partition(b'# Editable methods below\n')
assert boundary
assert hashlib.sha256(src).hexdigest()=='c894a2ddb6e783ecfbeb7cac6aa6ed77f71978b5bf590668ba039b4a83feb01c'
assert hashlib.sha256((ws/'flashes.csv').read_bytes()).hexdigest()=='327fb7719a011b60c471097af054759195a5d3f01f3670366ea63851c78a102b'
scope = dict(__file__=str(ws/'speller.py'))
exec(src,scope)
Speller = scope['Speller']
limits = np.array([3.18, 0.84, 0.804, 0.875, 0.272, 0.173])
worst = np.array([3.65, 0.96, 1.02, 1.0, 0.33, 0.235])

def grade(proc, seed):
    def post(*data):
        pickle.dump(data,proc.stdin,protocol=5)
        proc.stdin.flush()
    def read(n):
        x = np.frombuffer(proc.stdout.read(n*8),dtype='<f8')
        assert len(x)==n and np.isfinite(x).all()
        return x
    rows = []
    for r in range(len(PROFILES)):
        results = []
        for s in range(8):
            rng = np.random.SeedSequence([seed,r,s])
            layout = np.random.default_rng(rng.spawn(1)[0]).permutation(63)
            board = Speller(layout)
            trials = session(rng.spawn(1)[0],r,board)
            f,x,y,_ = zip(*(next(trials) for i in range(10)))
            post(layout,np.stack(f),np.stack(x),np.array(y))
            for f,x,y,clean in trials:
                risk = 0.
                for step in range(1,43):
                    n=step*12
                    post(step==1, f[:,n//2-6:n//2].copy(), x[n-12:n].copy())
                    z=read(64)
                    p=z[:63]
                    m=int(z[63])
                    assert z[63]==m and (m==-1 or m==p.argmax())
                    assert p.min()>=0 and p.max()<=1 and abs(p.sum()-1)<=1e-6
                    symbol=board.poll(m)
                    brier=1-2*p[y]+p@p
                    if 5<=step<=18:
                        risk+=brier
                    if symbol is None:
                        assert step<42
                        continue
                    assert step>=5
                    risk+=max(0,18-step)*brier
                    a=read(1+n*8)
                    assert a[0]>0
                    w=clean[:n]
                    err=np.linalg.norm(a[1:].reshape(n,8)-w)/np.linalg.norm(w)
                    gain=abs(np.log(a[0]/np.sqrt(np.mean(w*w))))
                    results.append([step/10,risk/14,-np.log(max(p[y],1e-6)),err,gain,symbol!=board.key_map[y]])
                    break
        row=np.mean(results,axis=0)
        rows.append(row)
        print(r,*np.round(row,6),flush=True)
    pooled=np.mean(rows,axis=0)
    print("pool",*np.round(pooled,8),flush=True)
    return np.all(pooled<=limits) and np.all(rows<=worst)

if __name__=='__main__':
    with subprocess.Popen([sys.executable,'-I','-B',str(here/'worker.py')],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        try:
            ok=grade(proc, 2001947552)
            pickle.dump(None,proc.stdin)
            proc.stdin.flush()
            assert proc.wait(timeout=10)==0
        finally:
            if proc.poll() is None:
                proc.kill()
    sys.exit(0 if ok else 1)
