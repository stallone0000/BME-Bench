import os,sys,subprocess,signal,time,pickle,threading,json,shutil,traceback
from pathlib import Path
from cohort import *
import engine

out=Path('/logs/verifier')
limits=np.array([[.63,.11,.085,.0825,.325,.113],[.68,.112,.0865,.0835,.333,.122],[.71,.114,.088,.085,.34,.132]])
metrics=['initial','material','bed','lift','strain','increment']
def memory():
    stats=dict(x.split() for x in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())
    return sum(int(stats[k]) for k in ('anon','kernel','shmem'))

def stage(root):
    src=Path('/workspace')
    code=root/'code'
    code.mkdir(mode=0o755)
    (code/'models').mkdir(mode=0o755)
    require((src/'models').is_dir() and not (src/'models').is_symlink(),'models')
    for f in ['engine.py','models/operators.py','models/__init__.py']:
        path=src/f
        require(path.is_file() and not path.is_symlink() and path.read_bytes()==Path(f).read_bytes(),'fixed '+f)
    for path in [Path('runner.py'),Path('engine.py'),*(src/'models').glob('*.py')]:
        require(path.is_file() and not path.is_symlink(),'regular sources')
        target=code/(path.relative_to(src) if path.is_absolute() else path)
        shutil.copyfile(path,target)
        target.chmod(0o444)
    home=root/'home'
    home.mkdir()
    os.chown(home,65534,65534)
    return code,home

def execute(code,home,batch,report):
    read,write=os.pipe()
    start=time.monotonic()
    proc=subprocess.Popen([sys.executable,'-IB','runner.py',str(write)],cwd=code,
        stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,pass_fds=(write,),start_new_session=True,
        user=65534,group=65534,extra_groups=[],env=dict(PATH='/usr/bin:/bin',HOME=str(home),
        TMPDIR=str(home),NUMBA_CACHE_DIR=str(home/'cache'),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
    os.close(write)
    stop=threading.Event()
    def kill():
        try:
            os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
    def monitor():
        while not stop.is_set():
            report['peak_bytes']=max(report['peak_bytes'],memory())
            if report['peak_bytes']>3*2**30 or time.monotonic()-start>480:
                report['worker_limit']='memory' if report['peak_bytes']>3*2**30 else 'timeout'
                kill()
                break
            stop.wait(.04)
    thread=threading.Thread(target=monitor)
    thread.start()
    replies=[]
    try:
        with os.fdopen(read,'rb') as stream:
            for raw,_,_ in batch:
                pickle.dump(raw,proc.stdin,protocol=5)
                proc.stdin.flush()
                payload=stream.read(1630*8)
                require(len(payload)==1630*8,'short reply at '+str(len(replies)))
                reply=np.frombuffer(payload,dtype='<f8').copy()
                require(np.isfinite(reply).all(),'nonfinite')
                replies.append(reply)
            proc.stdin.close()
            require(proc.wait()==0 and not stream.read(1),'abnormal exit or extra reply')
    finally:
        stop.set()
        thread.join()
        kill()
        proc.wait()
        report['worker_sec']=time.monotonic()-start
    require('worker_limit' not in report and report['worker_sec']<=480,'worker budget')
    return replies

def replay(batch,replies,report):
    values=[]
    for n,((raw,truth,_),packed) in enumerate(zip(batch,replies)):
        if n%6==0:
            state=engine.Sequence()
            prev=raw['V']
            A=0
        frame=state.frame(raw)
        (_,r0,t0),(s,r,p)=engine.replay(frame,packed)
        x=raw['V']+np.concatenate([raw['bulk'],raw['local']*raw['gate'][:,None,None]],2)@(packed[-22:]+.65*frame['memory'])
        barriers(raw,p,r,x,prev)
        prev=x
        err,A=errors(raw,truth,raw['V']@r0.T+t0,p,x,s,A)
        require(np.isfinite(err).all(),'metrics')
        values.append(err)
        report['cases'][n]['errors']=err.tolist()
        state.commit(raw,packed)
    report['peak_bytes']=max(memory(),report['peak_bytes'])
    require(report['peak_bytes']<=3*2**30,'memory')
    patient=np.mean(np.reshape(values,(20,6,6)),1)
    regime=np.mean(np.reshape(values,(10,12,6)),1)
    allmeans=np.array([np.mean(values,0),regime.max(0),patient.max(0)])
    report.update(worst=allmeans.tolist(),patient=patient.tolist(),regime=regime.tolist())
    for n,c in enumerate(report['cases']):
        means=np.array([allmeans[0],regime[n//12],patient[n//6]])
        c['misses']=[level+' '+metrics[k] for j,level in enumerate(['pool','regime','patient'])
                     for k in np.flatnonzero(means[j]>limits[j])]
        c['pass']=not c['misses']

def main():
    report=dict(metrics=metrics,limits=limits.tolist(),peak_bytes=0,
                cases=[{'family':names[n//12],'patient':n//6,'epoch':n%6,'pass':False} for n in range(120)])
    try:
        code,home=stage(Path(sys.argv[1]))
        batch=[item for i in range(20) for item in generate(i)]
        report['reference']=np.reshape([q[2] for q in batch],(20,6,6)).mean(1).tolist()
        replies=execute(code,home,batch,report)
        replay(batch,replies,report)
    except Exception as exc:
        traceback.print_exc()
        report['error']=str(exc)[:500]
    def counts(group):
        p=sum(x['pass'] for x in group)
        return {'total':len(group),'pass':p,'fail':len(group)-p}
    report['families']={name:counts([c for c in report['cases'] if c['family']==name]) for name in names}
    report['counts']=counts(report['cases'])
    (out/'results.json').write_text(json.dumps(report,allow_nan=False))
    (out/'reward.txt').write_text('1.0\n' if not report['counts']['fail'] and 'error' not in report else '0.0\n')
    print(report['counts'],report.get('worst'),report.get('worker_sec'),report['peak_bytes'])
