import hashlib, json, subprocess, sys, time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parent))
from acquire import sample, rays, translated, score, PROTOCOLS

threadpool_limits(1)
root=Path('/workspace')
seed=81506294
pooled=np.array([70,80,133,.241,.104])
ceiling=np.array([76,90.5,149,.280,.160])
start=time.monotonic()

def integrity():
    hashes=json.loads(Path(__file__).with_name('hashes.json').read_text())
    for name,digest in hashes.items():
        f=root/name
        if f.is_symlink() or not f.is_file():
            raise ValueError('missing '+name)
        buf=f.read_bytes()
        if name=='image_noise_diffusion.py':
            marker=b'# === Edit below this line ===\n'
            buf=buf[:buf.index(marker)+len(marker)]
        if hashlib.sha256(buf).hexdigest()!=digest:
            raise ValueError('protected source '+name)

def take(p,shape):
    n=4*int(np.prod(shape))
    buf=p.stdout.read(n)
    if len(buf)!=n:
        raise ValueError('worker output truncated')
    arr=np.frombuffer(buf,'<f4').reshape(shape)
    if not np.isfinite(arr).all():
        raise ValueError('non-finite')
    return arr

def run(p):
    all_scores=[]
    result=hashlib.sha256()
    for k in range(len(PROTOCOLS)):
        group=[]
        for j in range(6):
            q,ref=sample(seed,k,j)
            v=len(q['angles'])
            rng=np.random.default_rng([seed,310,k,j])
            x=rng.uniform(0,2,(24,24,24)).astype('f')
            d=rng.uniform(-2,2,(v,24)).astype('f')
            d[:2]=0
            d[2,:5]=[-2,-1,0,1,2]
            test=rng.uniform(-1,1,(v,24,40)).astype('f')
            p.stdin.write(bytes([v]))
            for a in (q['angles'],x,d,test):
                p.stdin.write(a.tobytes())
            p.stdin.flush()
            y=take(p,test.shape)
            grad=take(p,x.shape)
            target=translated(rays(x,q['angles']),d)
            if abs(target-y).max()>1.5e-4:
                raise ValueError('forward mismatch')
            for _ in range(2):
                h=rng.standard_normal(x.shape)
                expected=(translated(rays(h,q['angles']),d)*test).sum()
                if abs((grad*h).sum()-expected)>.005:
                    raise ValueError('adjoint mismatch')
            for key in ('blank','counts','scatter'):
                p.stdin.write(q[key].tobytes())
            p.stdin.flush()
            vol=take(p,x.shape)
            shift=take(p,d.shape)
            if vol.min()<0 or vol.max()>2 or abs(shift).max()>2 or shift[:2].any():
                raise ValueError('physical range')
            result.update(vol.tobytes()+shift.tobytes())
            group.append(score(ref,vol,shift))
        avg=np.mean(group,axis=0)
        print('group',k,*avg,flush=True)
        all_scores.append(avg)
    mat=np.array(all_scores)
    avg=mat.mean(0)
    print('mean',*avg)
    print('max',*mat.max(0))
    print('digest',result.hexdigest())
    return bool((avg<=pooled).all() and (mat<=ceiling).all())

if __name__=='__main__':
    integrity()
    p=subprocess.Popen(['python3','-I','-B','/workspace/worker.py'],cwd='/workspace',
                       stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        passed=run(p)
        p.stdin.close()
        if p.stdout.read(1) or p.wait()!=0:
            passed=False
    finally:
        if p.poll() is None:
            p.kill()
        p.wait()
        print('seconds',round(time.monotonic()-start,3))
        mem=Path('/sys/fs/cgroup/memory.peak')
        if mem.exists():
            print('peak_bytes',mem.read_text().strip())
    sys.exit(0 if passed else 1)
