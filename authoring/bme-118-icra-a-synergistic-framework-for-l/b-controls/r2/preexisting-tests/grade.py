import sys,os,subprocess,shutil,json,signal
from pathlib import Path
import numpy as np
sys.path[:0]=[os.getcwd(),'/tests']
from plant import simulate,families,regime

logs=Path('/logs/verifier')
cases=[]
metrics=['body','tracking','shear','jerk','thermal','aim']
RUN_LIMIT = [0.139, 0.64, 0.98, 0.0478, 1.02, 1.055]
POOL_LIMIT = [0.11, 0.439, 0.65, 0.0355, 0.895, 0.484]
TIP, DOSE, GAP, WORK = [1.745, 68, 4.93, 73.5]

def record(name,ok,**data):
    cases.append(dict(name=name,**{'pass':bool(ok)},**data))
    count=sum(c['pass'] for c in cases)
    groups={key:all(c['pass'] for c in cases if c['name'].split('/')[0]==key)
            for key in sorted(set(c['name'].split('/')[0] for c in cases))}
    result=dict(counts=dict(total=len(cases),**{'pass':count,'fail':len(cases)-count}),families=groups,cases=cases)
    (logs/'next').write_text(json.dumps(result,indent=2,allow_nan=False))
    (logs/'next').replace(logs/'results.json')

def check_memory():
    # Include any subprocesses under the worker UID. No GPU is exposed.
    rss=0
    for path in Path('/proc').glob('[0-9]*/status'):
        try:
            fields=dict(line.split(':',1) for line in path.read_text().splitlines() if ':' in line)
            if fields['Uid'].split()[0]=='65534':
                rss+=int(fields.get('VmRSS','0').split()[0])
        except (FileNotFoundError, ProcessLookupError):
            continue
    if rss>3*1024**2:
        raise MemoryError('aggregate worker RSS')

def exchange(frame):
    check_memory()
    packet=b''.join(np.asarray(x,dtype='d').tobytes() for x in (frame.k,frame.weight,*frame[1:4],*frame[5:]))
    proc.stdin.write(packet)
    proc.stdin.flush()
    reply=proc.stdout.read(111*8)
    a=np.frombuffer(reply,'d')
    if a.size!=111 or not np.isfinite(a).all(): raise ValueError('worker output')
    return a[:93].reshape(31,3),a[93:102],a[102:]

def main():
    global proc
    src=Path('/workspace/wbc')
    if src.is_symlink(): raise ValueError('package link')
    unchanged=[]
    for name in ['cosserat.py','control_node.py']:
        f=src/name
        if f.is_symlink() or not f.is_file():
            raise ValueError('invalid '+name)
        if f.read_bytes()==(Path('wbc')/name).read_bytes():
            unchanged.append(name)
    root=Path('submission')
    root.mkdir()
    for name in ['cpp','wbc']:
        shutil.copytree(name,root/name)
    shutil.copyfile('coefficients.bin',root/'coefficients.bin')
    shutil.copyfile('/tests/worker.py',root/'worker.py')
    for path in src.glob('*.py'):
        if path.name in ['__init__.py','runtime.py','config.py']: continue
        if path.is_symlink() or not path.is_file(): raise ValueError('invalid source')
        shutil.copyfile(path,root/'wbc'/path.name)
    os.chmod('.',0o711)
    # Keep the mandatory failure while measuring runnable starters on every run.
    record('integration',not unchanged,unchanged=unchanged)
    proc=subprocess.Popen([sys.executable,'-IB','worker.py'],cwd=root,user=65534,group=65534,
        extra_groups=[],start_new_session=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
        env={k:os.environ[k] for k in ('PATH','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    pooled=[]
    try:
        for i in range(len(regime)):
            family=families[regime[i]]+'/'+str(i)
            try:
                scores,peaks=simulate(i,exchange)
                pooled.append(scores)
                rms=np.sqrt(scores.mean(0))
                worst=np.sqrt(scores[:,1].max())
                ok=(np.all(rms <= RUN_LIMIT) and worst <= TIP and peaks[3] <= DOSE
                    and -peaks[4] >= GAP and peaks[5] <= WORK and peaks[6] <= 1e-7)
                record(family,ok,**dict(zip(metrics,rms)),max_tip=worst,max_dose=peaks[3],
                       max_work=peaks[5],min_gap=-peaks[4],actuator_ratios=peaks[:3].tolist(),overtravel=peaks[6])
            except ValueError as exc:
                record(family,False,error=str(exc))
                if str(exc)!='actuation': return
        proc.stdin.close()
        if proc.stdout.read(1) or proc.wait()!=0: raise ValueError('worker exit')
        rms=np.sqrt(np.concatenate(pooled).mean(0)) if pooled else np.zeros(6)
        record('pooled',len(pooled)==len(regime) and np.all(rms <= POOL_LIMIT),**dict(zip(metrics,rms)))
    finally:
        try: os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError: pass
    if all(c['pass'] for c in cases): (logs/'reward.txt').write_text('1.0\n')

def expired(*args): raise TimeoutError('560s guard')
signal.signal(signal.SIGALRM,expired)
signal.alarm(560)
try: main()
except Exception as exc: record('worker',False,error=str(exc)[:200])
