import io,socket,threading
import hashlib,json,os,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,'/tests')
import numpy as np
from acquire import series,measure,REGIMES,LIMIT,STEPS,REPEATS,COUNT

FIXED = {
'engine.py':'8fdbcb58ff65e8b1bc41deee9f9cc00bd6d448196abd60f735bbbaf897a77aa8',
'models/operators.py':'ca9d2f14c2cfa4a15fa5394a29f3288cf962a7e112813489df6c82c7bad33574',
'models/__init__.py':hashlib.sha256(b'').hexdigest()}
names = ['initial','material','bed','lift','strain','increment']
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

def memory():
    data = dict(line.split() for line in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())
    return sum(int(data[k]) for k in ('anon','shmem','kernel'))

def run(frames):
    env = dict(PATH='/usr/bin:/bin',HOME=str(root/'tmp'),TMPDIR=str(root/'tmp'),
               OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='1')
    start = time.monotonic()
    parent,child = socket.socketpair()
    p = subprocess.Popen([sys.executable,'-IB',root/'execute.py',str(child.fileno()),str(COUNT)],cwd=root,
        user=65534,group=65534,extra_groups=[],start_new_session=True,env=env,
        pass_fds=(child.fileno(),),stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL)
    child.close()
    errors = []
    stop = threading.Event()
    def monitor():
        try:
            while not stop.is_set():
                stats['peak_bytes'] = max(memory(),stats.get('peak_bytes',0))
                if stats['peak_bytes']>3*2**30:
                    raise MemoryError('working memory exceeded')
                if time.monotonic()-start>480:
                    raise TimeoutError('worker')
                stop.wait(.04)
        except Exception as exc:
            errors.append(exc)
            parent.shutdown(socket.SHUT_RDWR)
            p.kill()
    watchdog = threading.Thread(target=monitor)
    watchdog.start()
    rows = []
    try:
        with parent.makefile('rb') as buf:
            for raw,_,_ in frames:
                stream = io.BytesIO()
                np.savez(stream,**raw)
                parent.sendall(stream.tell().to_bytes(8,'little')+stream.getvalue())
                # A complete immutable answer is required before the next acquisition.
                packet = buf.read(1630*8)
                if len(packet)!=1630*8:
                    raise ValueError('incomplete answer')
                rows.append(np.frombuffer(packet,dtype='<f8').copy())
            if buf.read(1) or p.wait():
                raise ValueError('extra output or worker failure')
    finally:
        stop.set()
        watchdog.join()
        parent.close()
        try:
            os.killpg(p.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()
        stats.update(worker_sec=time.monotonic()-start,committed=len(rows))
        if errors:
            raise errors[0]
    return rows


def grade():
    stage()
    check('source',True)
    frames = [frame for i in range(COUNT//STEPS) for frame in series(i)]
    packed = run(frames)
    check('execution',True)
    # Import only the digest-checked forward model in this process.
    safe = root/'trusted'
    (safe/'models').mkdir(parents=True)
    for name in FIXED:
        shutil.copyfile(root/name,safe/name)
    sys.path.insert(0,str(safe))
    import engine
    scores = np.full((COUNT,len(names)),np.inf)
    for i,(row,(raw,truth,_)) in enumerate(zip(packed,frames)):
        group = REGIMES[i//(REPEATS*STEPS)][0]
        label = f'{group}/{i//STEPS%REPEATS}/{i%STEPS}'
        if i%STEPS==0:
            state = engine.Sequence()
            previous = 0.
        try:
            frame = state.frame(raw)
            init,result = engine.replay(frame,row)
            state.commit(raw,row)
            values,previous = measure(raw,truth,init,result,previous)
            if not np.isfinite(values).all():
                raise ValueError('nonfinite')
            scores[i] = values
            check(label,True,metrics=dict(zip(names,values.tolist())))
        except Exception as exc:
            check(label,False,error=str(exc))
    for j,rows in enumerate(scores.reshape(-1,STEPS,len(names))):
        avg = rows.mean(0)
        label = f'{REGIMES[j//REPEATS][0]}/sequence{j%REPEATS}'
        check(label,(avg<=LIMIT[2]).all(),metrics=dict(zip(names,avg.tolist())) if np.isfinite(avg).all() else {})
    for g,reg in enumerate(REGIMES):
        avg = scores.reshape(len(REGIMES),-1,len(names))[g].mean(0)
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
if passed==len(cases)==COUNT+COUNT//STEPS+len(REGIMES)+len(names)+3:
    (logs/'reward.txt').write_text('1.0\n')
