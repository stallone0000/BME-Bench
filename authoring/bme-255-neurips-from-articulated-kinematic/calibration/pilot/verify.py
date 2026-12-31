import hashlib
import pathlib
import subprocess
import sys
import types
import numpy as np

sys.path.insert(0, '/tests')
from phantom import PROFILES, scene

SEED = 22943153
COUNT = 16
POOL = np.array([0.,0.,0.,0.,0.])
WORST = np.array([0.,0.,0.,0.,0.])
source = pathlib.Path('/workspace/action_utils.py').read_bytes()
prefix,mark,_ = source.partition(b'# === TRACKING EXTENSION ===\n')
assert mark and hashlib.sha256(prefix).hexdigest() == '002f4b6edafa134ed63684ba59175b60541bd001519efaf36d6558a3bf776bab'
core = types.ModuleType('core')
exec(prefix,core.__dict__)

# Independent interpreter. Transfer only observations in, fixed-size poses out.
runner = """
import sys, numpy as np
sys.path.insert(0,'/workspace')
from action_utils import reconstruct
out = sys.stdout.buffer
sys.stdout = sys.stderr
for _ in range(int(sys.argv[1])):
    t,f,b,s = np.frombuffer(sys.stdin.buffer.read(32),'<f8')
    t = int(t)
    def take(shape):
        return np.frombuffer(sys.stdin.buffer.read(8*np.prod(shape)),'<f8').reshape(shape).copy()
    x = reconstruct(take((t,2,9,2)),take((t+6,9)),float(f),float(b),float(s))
    assert isinstance(x,np.ndarray) and x.dtype==np.float64 and x.shape==(t,9)
    out.write(x.tobytes())
"""

def score(q,x,f):
    if not (np.isfinite(x).all() and (abs(x[:,:2])<=40).all()
            and ((x[:,2]>=50)&(x[:,2]<=125)).all()
            and (np.linalg.norm(x[:,3:6],axis=1)<=2.5).all()
            and (abs(x[:,6])<=1.2).all()
            and ((x[:,7:]>=0)&(x[:,7:]<=.8)).all()):
        raise ValueError('state outside envelope')
    results = []
    for (_,s,p),(_,a,_),(_,_,h) in zip(core.fields(q,f),core.fields(x,f),core.fields(x,f,q)):
        union = np.count_nonzero(s)+np.count_nonzero(a)
        overlap = np.count_nonzero(s & a)
        mask = s.any(-1)
        d,r,u,v,z,c = [i[mask].astype(float)-j[mask] for i,j in zip(p,h)]
        results.append([1-2*overlap/union,1000*abs(d).mean(),
                        abs(r[s[mask,0]==0]).mean() if (s[mask,0]==0).any() else 0.,
                        np.sqrt(u*u+v*v+z*z).mean(),abs(c).mean()])
    return np.mean(results,axis=0)

def check():
    jobs = [scene(core,rng,p) for k,p in enumerate(PROFILES)
            for rng in [np.random.default_rng([SEED,k])] for _ in range(COUNT)]
    raw = b''.join(np.array([len(q),f,b,s]).tobytes()+pix.tobytes()+enc.tobytes()
                   for (pix,enc,f,b,s),q in jobs)
    output = subprocess.run([sys.executable,'-IB','-c',runner,str(len(jobs))],
                            cwd='/workspace',input=raw,stdout=subprocess.PIPE,check=True,timeout=480)
    tracks = np.frombuffer(output.stdout,'<f8').reshape(len(jobs),76,9)
    rows = np.array([score(q,x,data[2]) for (data,q),x in zip(jobs,tracks)])
    table = rows.reshape(len(PROFILES),COUNT,5).mean(axis=1)
    np.set_printoptions(precision=8, suppress=True)
    print('regimes', table, 'mean',table.mean(0),'max',table.max(0),sep='\n')
    print('violations', (table>WORST).sum(1))
    return np.all(table<=WORST) and np.all(table.mean(0)<=POOL)

if __name__ == '__main__':
    sys.exit(0 if check() else 1)
