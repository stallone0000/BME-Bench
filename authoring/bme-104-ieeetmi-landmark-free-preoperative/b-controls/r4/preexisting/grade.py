import os,sys,shutil,json,time,pickle,signal,subprocess,threading,traceback
from pathlib import Path
root=Path('/tests')
sys.path.insert(0,str(root))
from views import sequence,families,basis
from metrics import limits,names,reference,barrier,scores
import engine
import numpy as np

tmp=Path(sys.argv[1])
src=Path('/workspace')
cases=[]
report={'cases':cases}
peak=0

def check(group,name,passed,**info):
    cases.append(dict(family=group,name=name,**{'pass':bool(passed)},**info))

def memory():
    global peak
    stat=dict(line.split() for line in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())
    peak=max(peak,sum(int(stat[k]) for k in ('anon','shmem','kernel')))
    return peak<=3*1024**3

def stage():
    if (src/'models').is_symlink() or not (src/'models').is_dir(): raise ValueError('models')
    for file in ['engine.py','models/operators.py','models/__init__.py']:
        p=src/file
        if p.is_symlink() or not p.is_file() or p.read_bytes()!=(root/file).read_bytes(): raise ValueError(file)
    (tmp/'models').mkdir()
    for p in (src/'models').glob('*.py'):
        if p.is_file() and not p.is_symlink(): shutil.copyfile(p,tmp/'models'/p.name)
    for file in ['engine.py','worker.py']: shutil.copyfile(root/file,tmp/file)
    tmp.chmod(0o755)
    home=tmp/'scratch'
    home.mkdir()
    os.chown(home,65534,65534)
    return home

def execute(batch,home):
    read,write=os.pipe()
    start=time.monotonic()
    p=subprocess.Popen([sys.executable,'-IB','worker.py',str(write)],pass_fds=(write,),
        cwd=tmp,env=dict(os.environ,HOME=str(home),TMPDIR=str(home),CUDA_VISIBLE_DEVICES=''),
        stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,user=65534,group=65534,extra_groups=[],start_new_session=True)
    os.close(write)
    stop=threading.Event()
    def kill():
        try: os.killpg(p.pid,signal.SIGKILL)
        except ProcessLookupError: pass
    def monitor():
        while not stop.is_set():
            if not memory() or time.monotonic()-start>480:
                report['aborted']='memory' if not memory() else 'timeout'
                kill()
                break
            stop.wait(.04)
    thread=threading.Thread(target=monitor)
    thread.start()
    records=[]
    try:
        with os.fdopen(read,'rb') as stream:
            for j,(raw,truth) in enumerate(batch):
                p.stdin.write(pickle.dumps(raw,protocol=5))
                p.stdin.flush()
                data=stream.read(1630*8)
                if len(data)!=1630*8: raise ValueError('incomplete reply '+str(j))
                records.append(np.frombuffer(data,dtype='<f8').copy())
            p.stdin.close()
            if stream.read(1) or p.wait()!=0 or report.get('aborted'): raise ValueError('worker exit')
    finally:
        kill()
        stop.set()
        thread.join()
        p.wait()
        report['worker_seconds']=time.monotonic()-start
    return records

def main():
    home=stage()
    batch=[]
    minimum=[]
    for i in range(20):
        for raw,truth in sequence(i):
            if not raw['epoch']: prev=raw['V']
            minimum.append(reference(raw,truth,prev))
            prev=truth[0]
            batch.append((raw,truth))
    report['rigid_floor']=[float(np.max(np.mean(np.reshape(minimum,(-1,n)),1))) for n in [120,12,6]]
    assert np.all(np.array(report['rigid_floor'])<=[.52,.56,.59])
    packets=execute(batch,home)
    check('execution','stages',True)
    values=[]
    for j,((raw,truth),packed) in enumerate(zip(batch,packets)):
        if j%6==0:
            state=engine.Sequence()
            prev=raw['V']
            A=0
        f=state.frame(raw)
        init,final=engine.replay(f,packed)
        X=f['V']+basis(f)@(packed[-22:]+.65*f['memory'])
        state.commit(raw,packed)
        reason=''
        try: barrier(f,final[2],final[1],X,prev)
        except ValueError as ex: reason=str(ex)
        prev=X
        errors,A=scores(f,truth,init,final,X,A)
        values.append(errors)
        check(families[j//12],f'frame {j}',not reason,reason=reason,metrics=errors.tolist())
    for k,n in enumerate([120,12,6]):
        means=np.reshape(values,(-1,n,6)).mean(1)
        for i,row in enumerate(means):
            group='pooled' if not k else families[i*n//12]
            for key,x,limit in zip(names,row,limits[k]):
                check(group,f'{n} frames {i} {key}',x<=limit,value=x,maximum=limit)
    check('execution','memory',memory())

try: main()
except Exception as ex:
    traceback.print_exc()
    check('execution','abort',False,reason=str(ex)[:300])
def counts(items):
    p=sum(item['pass'] for item in items)
    return {'total':len(items),'pass':p,'fail':len(items)-p}
report.update(counts=counts(cases),peak_bytes=peak,
              families={key:counts([x for x in cases if x['family']==key]) for key in families+['execution','pooled']})
Path('results.json').write_text(json.dumps(report,allow_nan=False))
Path('reward.txt').write_text('0.0\n' if report['counts']['fail'] else '1.0\n')
print(report['counts'])
