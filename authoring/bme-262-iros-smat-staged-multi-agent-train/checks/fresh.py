import hashlib, json, sys, subprocess, struct, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plant import bench, PROFILES, START, END
from limits import POOL, WORST, FIXED

ROOT=Path.cwd()
HERE=Path(__file__).resolve().parent
def validate():
    for name,digest in FIXED.items():
        data=Path(name).read_bytes()
        if name=='exo_policy.py':
            data=data.split(b'# Compensation extension\n')[0]
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError('modified fixed controller or model')
validate()
ns={'__file__':str(ROOT/'exo_policy.py')}
exec(Path('exo_policy.py').read_bytes().split(b'# Compensation extension\n')[0],ns)
ExoPolicy=ns['ExoPolicy']

def exchange(p,f):
    optical=f['optic'] if f['optic'] is not None else [0]*4
    p.stdin.write(struct.pack('<14d',f['k'],*f['enc'],*optical,*f['u'],f['limit'],f['d'],f['g']))
    p.stdin.flush()
    reply=p.stdout.read(48)
    if len(reply)!=48:
        raise ValueError(f"Controller stopped before returning a full response at tick {f['k']}")
    return np.frombuffer(reply,'<f8')

def trial(p,profile,seed):
    gait=bench(profile,np.random.default_rng(seed),np.loadtxt('hips.txt'))
    next(gait)
    teacher=ExoPolicy()
    live=ExoPolicy()
    request=np.zeros(2)
    rows=[]
    for k in range(END):
        f,z=gait.send(request)
        target=teacher.step(*z).astype(float)
        result=exchange(p,f)
        obs,cmd=result[:4],result[4:]
        nominal=live.step(*obs).astype(float)
        if (not np.isfinite(result).all() or max(abs(obs[:2]))>1.5 or
            max(abs(obs[2:]))>10 or max(abs(cmd))>.95+1e-8 or
            max(abs(cmd-nominal))>.60+1e-7):
            raise ValueError(f'invalid output at {k}')
        if k<START:
            request=np.clip(target,-.90,.90) if f['limit'] else np.zeros(2)
            continue
        delta=cmd-(request if k>START else 0)
        if max(abs(delta))>.40+1e-8:
            raise ValueError(f'slew at {k}')
        request=cmd
        if k>=START+15:
            u=f['u']
            omega=z[2:]
            r=np.clip(omega/2,-1,1)
            rows.append([np.mean((obs[:2]-z[:2])**2+.01*(obs[2:]-omega)**2),
                         np.mean((u-target)**2),
                         np.maximum(.20*abs(u)-u*omega,0).mean(),
                         np.mean(.15*(u-r)**2+2*np.maximum(abs(u)-.8,0)**2),
                         np.mean(delta**2)])
    score=np.mean(rows,axis=0)
    score[[0,1,4]]=score[[0,1,4]]**.5
    return score

def run(seed):
    t=time.monotonic()
    p=subprocess.Popen([sys.executable,'-I',str(HERE/'worker.py')],
                      stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        scores=np.array([trial(p,x,[seed,j]) for j,x in enumerate(PROFILES)])
    finally:
        p.stdin.close()
        p.terminate()
        p.wait()
    pooled=scores.mean(0)
    worst=scores.max(0)
    print(json.dumps(dict(seed=seed,scores=scores.tolist(),pool=pooled.tolist(),
                          worst=worst.tolist(),elapsed=time.monotonic()-t,
                          passed=bool((pooled<=POOL).all() and (worst<=WORST).all()))),flush=True)
    return int((pooled<=POOL).all() and (worst<=WORST).all())
if __name__=='__main__':
    sys.exit(1-run(int(sys.argv[1]) if len(sys.argv)>1 else 35107943))
