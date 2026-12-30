import os,sys,io,json,time,struct,subprocess,shutil,signal,threading,traceback
from pathlib import Path
import engine
from views import *

limits=np.array([[0.71, 0.11, 0.0845, 0.0825, 0.325, 0.138],
                 [0.76, 0.112, 0.0855, 0.0835, 0.333, 0.142],
                 [0.796, 0.114, 0.087, 0.085, 0.34, 0.145]])
metrics=['initial','material','bed','lift','strain','increment']
def rms(x): return np.sqrt(np.mean(np.sum(x*x,axis=-1)))
def score(raw,truth,out,prev,A):
    (s0,R0,t0),(s,R,P)=engine.replay(raw,out)
    V,F=raw['V'],raw['F']
    d=out[-22:]+.65*raw['memory']
    X=V+raw['bulk']@d[:6]+raw['gate'][:,None]*(raw['local']@d[6:])
    barriers(raw,X,P,R,prev)
    Y,Q,scale=truth
    err=centered(X)-centered(Y)
    depth,T,L=render(Q,F,raw['K'])
    hit=depth.ravel()>0
    E=edges(F)
    return [rms(V@R0.T+t0-Q),np.percentile(np.linalg.norm(P-Q,axis=1),95),
            rms((P-Q)[raw['material'][:,0]<-.5]),
            rms(interp(P-s/scale*Q,T[hit],L[hit])),
            100*np.sqrt(np.mean(((length(P,E)-length(Q,E))/length(V,E))**2)),
            rms(err-A)],X,err

base=Path(__file__).parent
src=Path('/workspace')
work=Path(sys.argv[1])
log=Path('/logs/verifier')
cases=[]
result=dict(cases=cases,families={},metrics=metrics,peak_bytes=0)
def check(name,values,bounds):
    cases.append(dict(name=name,values=values.tolist(),limits=bounds.tolist(),passed=bool(np.all(values<=bounds))))
def memory():
    stats=dict(line.split() for line in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())
    total=sum(int(stats[k]) for k in ['anon','shmem','kernel'])
    result['peak_bytes']=max(total,result['peak_bytes'])
    if total>3*2**30: raise MemoryError('3 GiB')

def run():
    if (src/'models').is_symlink() or not (src/'models').is_dir(): raise ValueError('models')
    for path in ['engine.py','models/operators.py','models/__init__.py']:
        p=src/path
        if p.is_symlink() or not p.is_file() or p.read_bytes()!=(base/path).read_bytes():
            raise ValueError(path)
    (work/'models').mkdir()
    for p in (src/'models').glob('*.py'):
        if p.is_file() and not p.is_symlink(): shutil.copyfile(p,work/'models'/p.name)
    for p in ['engine.py','worker.py']: shutil.copyfile(base/p,work/p)
    for p in [work,*work.rglob('*')]: p.chmod(0o755 if p.is_dir() else 0o644)
    env=dict(PATH=os.environ['PATH'],HOME='/tmp',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
             OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',NUMBA_CACHE_DIR='/tmp/numba')
    worker=subprocess.Popen([sys.executable,'-IB','worker.py'],cwd=work,env=env,user=65534,group=65534,
        extra_groups=[],stdin=subprocess.PIPE,stdout=subprocess.PIPE,start_new_session=True)
    stop=threading.Event()
    def kill():
        try: os.killpg(worker.pid,signal.SIGKILL)
        except ProcessLookupError: pass
    def watch():
        start=time.monotonic()
        try:
            while not stop.wait(.04):
                memory()
                if time.monotonic()-start>480: raise TimeoutError('worker')
        except Exception as exc:
            result['failure']=repr(exc)
            kill()
    thread=threading.Thread(target=watch)
    thread.start()
    scores=[]
    try:
        for j in range(20):
            seq=engine.Sequence()
            A=0
            vals=[]
            for raw,truth in sequence(j):
                if not vals: prev=raw['V']
                buf=io.BytesIO()
                np.savez(buf,**raw)
                worker.stdin.write(struct.pack('<Q',buf.tell())+buf.getvalue())
                worker.stdin.flush()
                out=np.frombuffer(worker.stdout.read(1630*8),dtype='<f8')
                if len(out)!=1630 or not np.isfinite(out).all(): raise ValueError('invalid reply')
                val,prev,A=score(seq.frame(raw),truth,out,prev,A)
                seq.commit(raw,out)
                vals.append(val)
            scores.append(vals)
            check(names[j//2]+'/'+str(j%2),np.mean(vals,0),limits[2])
        worker.stdin.close()
        if worker.stdout.read(1) or worker.wait()!=0: raise ValueError('worker exit')
        memory()
        if 'failure' in result: raise RuntimeError('monitor')
    finally:
        stop.set()
        kill()
        worker.wait()
        thread.join()
    scores=np.array(scores)
    for i,name in enumerate(names):
        sub=scores[2*i:2*i+2].mean((0,1))
        check(name,sub,limits[1])
        result['families'][name]=dict(mean=sub.tolist(),passed=all(x['passed'] for x in cases if x['name'].startswith(name)))
    check('pooled',scores.mean((0,1)),limits[0])
    result['frames']=scores.tolist()

try:
    run()
except BaseException as exc:
    traceback.print_exc()
    result.setdefault('failure',repr(exc))
for name in names:
    result['families'].setdefault(name,dict(passed=False))
    for key in [name,*[name+'/'+str(j) for j in range(2)]]:
        if not any(c['name']==key for c in cases): cases.append(dict(name=key,passed=False))
if not any(c['name']=='pooled' for c in cases): cases.append(dict(name='pooled',passed=False))
passed=sum(c['passed'] for c in cases)
result['counts']={'total':31,'pass':passed,'fail':31-passed}
(log/'results.json').write_text(json.dumps(result,allow_nan=False))
(log/'reward.txt').write_text('1.0\n' if passed==31 and 'failure' not in result else '0.0\n')
