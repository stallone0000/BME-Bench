from pathlib import Path
import sys, os, pickle, tempfile, subprocess, hashlib, shutil, time
import numpy as np

HERE=Path(__file__).resolve().parent
WS=Path('/workspace')
SEED=624885304
N=40
POOLED=np.array([.055,.347,1.29,1.678,1.81])
WORST=np.array([.066,.427,1.6,2.095,2.206])

def require(cond,msg):
    if not cond:
        raise ValueError(msg)

def stage(root):
    ref=root/'truth'
    ref.mkdir(mode=0o700)
    work=root/'entry'
    work.mkdir()
    for line in (HERE/'immutable.txt').read_text().splitlines():
        digest,name=line.split()
        data=(WS/name).read_bytes()
        require(hashlib.sha256(data).hexdigest()==digest,'modified '+name)
        for folder in (work,ref):
            (folder/name).write_bytes(data)
    for name in ['evaluateModel.py','runSim.hpp']:
        path=WS/name
        require(path.is_file() and not path.is_symlink() and path.stat().st_size<512*1024,'bad source')
        (work/name).write_bytes(path.read_bytes())
    shutil.copyfile(HERE/'reference.hpp',ref/'runSim.hpp')
    shutil.copyfile(HERE/'worker.py',work/'worker.py')
    os.chown(work,65534,65534)
    subprocess.run(['sh','build.sh'],cwd=ref,check=True)
    sys.path[:0]=[str(ref),str(HERE)]
    return work

def invoke(work,*args):
    env=dict(PATH='/usr/bin:/bin',HOME=str(work),TMPDIR=str(work),
             OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    return subprocess.Popen(['/usr/bin/python3','-IB','worker.py',*args],cwd=work,
          user=65534,group=65534,extra_groups=[],env=env,stdin=subprocess.DEVNULL)

def grade(root):
    start=time.monotonic()
    work=stage(root)
    from engine import predict
    from cohort import generate
    from metrics import errors
    require(invoke(work,'build').wait(timeout=60)==0,'build failed')
    records=[generate(SEED,r,i) for r in range(12) for i in range(N)]
    # Workers receive noisy observations only. Return a fixed-width float vector.
    size=11+192*31
    table=np.empty((len(records),size))
    jobs=[]
    for j in range(2):
        with (work/f'in{j}').open('wb') as f:
            pickle.dump([c for c,_,_ in records[j::2]],f)
        jobs.append(invoke(work,f'in{j}',f'out{j}'))
    try:
        statuses=[job.wait(timeout=max(1,550-time.monotonic()+start)) for job in jobs]
    finally:
        for job in jobs:
            if job.poll() is None:
                job.kill()
                job.wait()
    require(not any(statuses),'entry failed')
    for j in range(len(jobs)):
        out=work/f'out{j}'
        require(not out.is_symlink() and out.is_file() and out.stat().st_size==table[j::2].nbytes,'bad result size')
        table[j::2]=np.fromfile(out,dtype=float).reshape(-1,size)
    require(np.isfinite(table).all(),'nonfinite output')
    scores=[]
    worst_diff=0.
    mass=0.
    for (case,truth,actual),row in zip(records,table):
        z=row[:11]
        require(np.max(abs(z))<=.30,'bounds')
        s,y=predict(case,z)
        state=row[11:11+192*15].reshape(192,15)
        signal=row[11+192*15:].reshape(192,16)
        require(np.isfinite(s).all() and np.isfinite(y).all(),'invalid solution branch')
        diff=max(np.max(abs(s-state)),np.max(abs(y-signal)))
        worst_diff=max(diff,worst_diff)
        require(diff<=2.e-4,'trajectory mismatch')
        require((state[:,0]<0).all() and (state[:,2:]>0).all() and (signal[:,:6]>0).all(),'nonphysical')
        mass=max(mass,np.max(abs(state[:,7:].sum(1)-sum(case['init'][7:]))))
        require(mass<=1.e-5,'blood volume not conserved')
        scores.append(errors(z,truth,y,actual))
    scores=np.array(scores).reshape(12,N,5)
    groups=scores.mean(1)
    avg=scores.mean((0,1))
    print('axes: log pressure volume flow stress')
    for r,v in enumerate(groups):
        print('group',r,' '.join('%.8f'%x for x in v),'misses',int(sum(v>WORST)))
    print('mean',*avg)
    print('worst',*groups.max(0))
    print('mass',mass,'trace',worst_diff,'sha256',hashlib.sha256(table.tobytes()).hexdigest())
    print('elapsed',round(time.monotonic()-start,2))
    require((avg<=POOLED).all() and (groups<=WORST).all(),'metric limits')

with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    root.chmod(0o711)
    grade(root)
