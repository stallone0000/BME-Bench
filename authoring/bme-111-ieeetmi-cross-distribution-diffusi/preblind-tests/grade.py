import hashlib
import io
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np

root = Path('/workspace')
suite = Path(__file__).resolve().parent
trusted = tempfile.TemporaryDirectory()
sys.path[:0] = [str(suite), trusted.name]
for line in (suite/'fixed.sha256').read_text().splitlines():
    expected,name = line.split()
    path = root/name
    content = path.read_bytes()
    if path.is_symlink() or hashlib.sha256(content).hexdigest()!=expected:
        raise RuntimeError('protected file changed')
    (Path(trusted.name)/name).write_bytes(content)
from scans import generate, SCANS, mix
from metrics import scores
from sampler import Sampler

POOL = np.array([0.0121, 0.0131, 0.014, 0.005, 0.0908, 0.0389])
CAP = np.array([0.0149, 0.0178, 0.0172, 0.00755, 0.109, 0.0478])


def check(condition,tag):
    if not condition:
        raise ValueError(tag)


def read(worker,shape):
    raw=worker.stdout.read(int(np.prod(shape))*8)
    a=np.frombuffer(raw,dtype='<f8').reshape(shape)
    check(np.isfinite(a).all(),'nonfinite')
    return a


def evaluate(worker,sampler,i):
    data,truth=generate(i)
    buf=io.BytesIO()
    np.savez(buf,**{k:v for k,v in data.items() if k not in ('rays','mask')})
    payload=buf.getvalue()
    worker.stdin.write(len(payload).to_bytes(8,'little')+payload)
    sino=data['y'].shape
    image=truth[0].shape
    x=np.zeros(image)
    rng=np.random.default_rng(456879+i)
    for stage in range(4):
        f,g=rng.normal(size=image),rng.normal(size=sino)
        worker.stdin.write(x.astype('<f8').tobytes())
        worker.stdin.flush()
        z=read(worker,image)
        d=read(worker,sino[:2])
        b=read(worker,(sino[2],))
        t,w=read(worker,(2,))
        check((z>=0).all() and (z<=2.5).all() and not z[:,~data['mask']].any(),'image support')
        check((abs(d)<=.4).all() and (abs(b)<=1.5).all(),'detector range')
        locked=~data['valid'].any(2)
        check(np.array_equal(d[locked],data['encoder'][locked]),'missing readout')
        check(t in (0,1) and 0<=w<=1.5,'prior controls')
        # Separate exchanges avoid pipe-capacity dependence.
        worker.stdin.write(f.tobytes())
        worker.stdin.flush()
        af=read(worker,sino)
        raw=np.stack([a@r.ravel() for a,r in zip(data['rays'],f)]).reshape(sino)
        check(np.max(abs(mix(raw,d)-af))<=1e-7,'forward')
        worker.stdin.write(g.tobytes())
        worker.stdin.flush()
        at=read(worker,image)
        ref=np.stack([a.T@r.ravel() for a,r in zip(data['rays'],mix(g,-d))]).reshape(image)
        check(np.max(abs(ref-at))<=1e-7,'adjoint')
        x=sampler.advance(z,data['mask'],stage,int(t),float(w))
    return scores(data,truth,(x,d,b))


def main():
    start=time.monotonic()
    sampler=Sampler()
    with tempfile.TemporaryDirectory() as tmp:
        dest=Path(tmp)
        for name in ('worker.py','geometry.py','leapCT.py','detector.py'):
            path=(Path(trusted.name) if name in ("worker.py","geometry.py") else root)/name
            check(path.is_file() and not path.is_symlink(),'required module')
            shutil.copyfile(path,dest/name)
            (dest/name).chmod(0o644)
        dest.chmod(0o755)
        proc=subprocess.Popen([sys.executable,'-IB',str(dest/'worker.py')],cwd=tmp,
               stdin=subprocess.PIPE,stdout=subprocess.PIPE,user=65534,group=65534,
               extra_groups=[],env={'PATH':'/usr/bin:/bin','HOME':'/tmp',
               'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
        try:
            rows=[]
            for i in range(len(SCANS)):
                m=evaluate(proc,sampler,i)
                print('case',i,*m,'failed',np.flatnonzero(m>CAP).tolist(),flush=True)
                rows.append(m)
            proc.stdin.close()
            check(proc.wait(timeout=10)==0,'worker exit')
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    pool=np.mean(rows,axis=0)
    worst=np.max(rows,axis=0)
    print('mean',*pool)
    print('max',*worst)
    print('seconds',time.monotonic()-start)
    if np.all(pool<=POOL) and np.all(worst<=CAP):
        Path('/logs/verifier/reward.txt').write_text('1.0\n')


if __name__=='__main__':
    try:
        main()
    except ValueError as error:
        print("Invalid response", error)
