import sys,os,json,hashlib,subprocess,time,signal,threading,pickle,shutil
from pathlib import Path
sys.path.insert(0,'/tests')
import numpy as np
from acquisitions import groups,build
from metrics import measure,limits

log=Path('/logs/verifier')
work=Path(sys.argv[1])
src=Path('/workspace')
fixed={'engine.py':'d69c19ff7d60612358325b81536a67a119fbb00e05d70f6cff45aef932152072',
       'models/operators.py':'ca9d2f14c2cfa4a15fa5394a29f3288cf962a7e112813489df6c82c7bad33574',
       'models/__init__.py':hashlib.sha256(b'').hexdigest()}
report={'families':{},'cases':[]}
def check(group,case,ok,**details):
    report['cases'].append(dict(group=group,case=case,**{'pass':bool(ok)},**details))
    stats=report['families'].setdefault(group,dict(total=0,weight=1/12 if group in groups else 0))
    stats['total']+=1
    key='pass' if ok else 'fail'
    stats[key]=stats.get(key,0)+1

def run():
    work.chmod(0o755)
    (work/'models').mkdir()
    if (src/'models').is_symlink(): raise ValueError('models')
    for name in fixed:
        f=src/name
        if f.is_symlink() or not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=fixed[name]:
            raise ValueError(name)
        shutil.copyfile(f,work/name)
    sys.path.insert(0,str(work))
    import engine
    for f in (src/'models').glob('*.py'):
        if f.is_file() and not f.is_symlink() and str(f.relative_to(src)) not in fixed:
            shutil.copyfile(f,work/'models'/f.name)
    shutil.copyfile('worker.py',work/'worker.py')
    tmp=work/'tmp'
    tmp.mkdir(mode=0o700)
    os.chown(tmp,65534,65534)
    frames=[build(i,j) for i in range(12) for j in range(3)]
    order=np.random.default_rng(512313).permutation(36)
    start=time.monotonic()
    with (work/'output').open('wb') as out:
        proc=subprocess.Popen([sys.executable,'-IB','worker.py'],cwd=work,stdin=subprocess.PIPE,
              stdout=out,stderr=subprocess.DEVNULL,user=65534,group=65534,extra_groups=[],
              start_new_session=True,env=dict(os.environ,HOME=str(tmp),TMPDIR=str(tmp)))
        def feed():
            try:
                with proc.stdin:
                    for i in order: pickle.dump(frames[i][0],proc.stdin,protocol=5)
            except BrokenPipeError: pass
        feeder=threading.Thread(target=feed,daemon=True)
        feeder.start()
        peak=0
        try:
            while proc.poll() is None:
                mem=dict(line.split() for line in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())
                peak=max(peak,int(mem['anon'])+int(mem['shmem']))
                if peak>3*2**30: raise MemoryError()
                if time.monotonic()-start>480: raise TimeoutError()
                time.sleep(.04)
        finally:
            try: os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            proc.wait()
            report.update(worker_sec=time.monotonic()-start,peak_bytes=peak)
    data=np.fromfile(work/'output','<f8')
    if proc.returncode or data.size!=36*1630: raise ValueError('worker failed')
    rows=np.full((36,6),np.nan)
    for i,packed in zip(order,data.reshape(36,-1)):
        raw,truth=frames[i]
        try:
            if not np.isfinite(packed).all(): raise ValueError('invalid return')
            rows[i]=measure(raw,truth,engine.replay(raw,packed))
        except Exception as exc:
            check(groups[i//3],int(i),False,error=str(exc))
        else:
            check(groups[i//3],int(i),np.all(rows[i]<=limits[2]),values=rows[i].tolist())
    for group,block in zip((*groups,'pooled'),[*rows.reshape(12,3,6),rows]):
        avg=block.mean(0)
        check(group,'mean',np.all(avg<=limits[int(group!='pooled')]),
              values=avg.tolist() if np.isfinite(avg).all() else None)
try:
    run()
except Exception as exc:
    check('execution','worker',False,error=repr(exc))
n=len(report['cases'])
p=sum(c['pass'] for c in report['cases'])
report['counts']={'total':n,'pass':p,'fail':n-p}
(log/'results.json').write_text(json.dumps(report,allow_nan=False,indent=2))
if p==n==49: (log/'reward.txt').write_text('1.0\n')
