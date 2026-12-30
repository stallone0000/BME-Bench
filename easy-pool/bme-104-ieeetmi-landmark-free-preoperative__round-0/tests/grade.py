import hashlib,json,os,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,'/tests')
import numpy as np
from acquire import generate,measure,REGIMES,LIMIT

FIXED = {
'engine.py':'d69c19ff7d60612358325b81536a67a119fbb00e05d70f6cff45aef932152072',
'models/operators.py':'ca9d2f14c2cfa4a15fa5394a29f3288cf962a7e112813489df6c82c7bad33574',
'models/__init__.py':hashlib.sha256(b'').hexdigest()}
names = ['initial','material','visible','silhouette','strain','scale']
logs = Path('/logs/verifier')
root = Path(sys.argv[1])
cases = []
stats = {}
def check(name,passed,**info):
    cases.append(dict(name=name,**{'pass':bool(passed)},**info))

def stage():
    src = Path('/workspace')
    if (src/'models').is_symlink():
        raise ValueError('invalid package')
    root.chmod(0o755)
    (root/'models').mkdir(mode=0o755)
    for p in [src/'engine.py',*(src/'models').glob('*.py')]:
        if p.is_file() and not p.is_symlink():
            target = root/p.relative_to(src)
            shutil.copyfile(p,target)
            target.chmod(0o444)
    for name,digest in FIXED.items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    shutil.copyfile('/tests/execute.py',root/'execute.py')
    (root/'execute.py').chmod(0o444)
    (root/'tmp').mkdir()
    os.chown(root/'tmp',65534,65534)
    for i in range(36):
        raw,_,_ = generate(i)
        np.savez(root/f'{i}.npz',**raw)
        (root/f'{i}.npz').chmod(0o444)

def memory():
    data = dict(line.split() for line in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())
    return sum(int(data[k]) for k in ('anon','shmem','kernel'))

def run():
    env = dict(PATH='/usr/bin:/bin',HOME=str(root/'tmp'),TMPDIR=str(root/'tmp'),
               OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='1')
    with open(root/'packed','w+b') as out:
        fd = out.fileno()
        start = time.monotonic()
        p = subprocess.Popen([sys.executable,'-IB',root/'execute.py',str(fd)],cwd=root,
            user=65534,group=65534,extra_groups=[],start_new_session=True,env=env,
            pass_fds=(fd,),stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL)
        peak = 0
        try:
            while p.poll() is None:
                peak = max(peak,memory())
                if peak>3*2**30:
                    raise MemoryError('working memory exceeded')
                if time.monotonic()-start>480:
                    raise TimeoutError('worker')
                time.sleep(.04)
        finally:
            try:
                os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
            stats.update(worker_sec=time.monotonic()-start,peak_bytes=peak)
        if p.returncode or os.fstat(fd).st_size!=36*1630*8:
            raise ValueError('worker failed or incomplete')
        out.seek(0)
        return np.frombuffer(out.read(),dtype='<f8').copy().reshape(36,1630)

def grade():
    stage()
    check('source',True)
    packed = run()
    check('execution',True)
    # Only fixed imports in the privileged process.
    safe = root/'trusted'
    (safe/'models').mkdir(parents=True)
    for name in FIXED:
        shutil.copyfile(root/name,safe/name)
    sys.path.insert(0,str(safe))
    import engine
    scores = np.full((36,6),np.inf)
    for i,row in enumerate(packed):
        group = REGIMES[i//3][0]
        label = f'{group}/{i%3}'
        try:
            raw,truth,_ = generate(i)
            init,result = engine.replay(raw,row)
            values = measure(raw,truth,init,result)
            if not np.isfinite(values).all():
                raise ValueError('nonfinite')
            scores[i] = values
            check(label,(values<=LIMIT[2]).all(),metrics=dict(zip(names,values.tolist())))
        except Exception as exc:
            check(label,False,error=str(exc))
    for g,reg in enumerate(REGIMES):
        avg = scores[g*3:g*3+3].mean(0)
        check(reg[0]+'/mean',(avg<=LIMIT[1]).all(),metrics=dict(zip(names,avg.tolist())) if np.isfinite(avg).all() else {})
    for key,v,cap in zip(names,scores.mean(0),LIMIT[0]):
        check('pooled/'+key,v<=cap,value=float(v) if np.isfinite(v) else None)
    check('memory',memory()<=3*2**30)
try:
    grade()
except Exception as exc:
    traceback.print_exc()
    check('failure',False,error=str(exc))
families = {}
for c in cases:
    group = c['name'].split('/')[0]
    families[group] = families.get(group,True) and c['pass']
passed = sum(c['pass'] for c in cases)
counts = {'total':len(cases),'pass':passed,'fail':len(cases)-passed}
(logs/'results.json').write_text(json.dumps(dict(counts=counts,families=families,cases=cases,**stats),allow_nan=False,indent=2))
print(counts,stats)
if passed==len(cases)==57:
    (logs/'reward.txt').write_text('1.0\n')
