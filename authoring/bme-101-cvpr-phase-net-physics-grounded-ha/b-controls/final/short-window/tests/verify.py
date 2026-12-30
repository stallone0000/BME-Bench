import os,sys,json,subprocess,hashlib,signal,time,threading
from pathlib import Path
sys.path.insert(0,os.path.dirname(__file__))
import numpy as np
import torch
from core import Readout
from camera import limits,recording

torch.set_num_threads(1)
workers=[]
logs=Path('/logs/verifier')
peak=0
def monitor():
    global peak
    while True:
        total=0
        for pid in [os.getpid()]+[w.pid for w in workers]:
            try:
                with open(f'/proc/{pid}/smaps_rollup') as f:
                    total+=int(next(x for x in f if x.startswith('Pss:')).split()[1])
            except (OSError,StopIteration):
                try:
                    total+=int(Path(f'/proc/{pid}/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')//1024
                except OSError: pass
        peak=max(peak,total)
        if peak>3*1024**2:
            os.kill(os.getpid(),signal.SIGUSR1)
            return
        time.sleep(.15)

def memory(*args):
    raise MemoryError('combined memory')
def launch(name,uid):
    path=Path('/workspace')/(name+'.py')
    assert path.is_file() and not path.is_symlink()
    code=path.read_bytes()
    w=subprocess.Popen([sys.executable,'-IB','-c',Path('worker.py').read_text(),name],
        cwd='/',user=uid,group=uid,extra_groups=[],stdin=-1,stdout=-1,stderr=-3,
        env=dict(PATH=os.environ['PATH'],HOME='/nonexistent',OPENBLAS_NUM_THREADS='1',
                 MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES=''))
    workers.append(w)
    w.stdin.write(str(len(code)).encode()+b'\n'+code)
    return w

def stream(w,data,shape,lo,hi):
    result=np.empty((len(data),*shape))
    w.stdin.write(b'S')
    for i,x in enumerate(data):
        w.stdin.write(x.tobytes())
        w.stdin.flush()
        b=w.stdout.read(result[i].nbytes)
        if len(b)!=result[i].nbytes: raise ValueError(f'worker exited at {i}')
        y=np.frombuffer(b,'d').reshape(shape)
        if not (np.isfinite(y).all() and (lo<=y).all() and (y<=hi).all()):
            raise ValueError(f'invalid output at {i}')
        result[i]=y
    return result

names=['regional','pulse','slope','rate','blackout']
cases=[]
def score(r,records):
    family='pooled' if r==12 else f'R{r+1:02}'
    for j,name in enumerate(names):
        value=float(np.mean(np.concatenate([x[j] for x in records])))
        if j!=3: value=value**.5
        cases.append(dict(family=family,name=name,value=value,limit=limits[r,j],passed=bool(value<=limits[r,j])))
def save(error=None):
    families={}
    for c in cases:
        f=families.setdefault(c['family'],dict(total=0,pass_count=0,fail=0))
        f['total']+=1
        f['pass_count' if c['passed'] else 'fail']+=1
    p=sum(int(c['passed']) for c in cases)
    counts={'total':len(cases),'pass':p,'fail':len(cases)-p}
    (logs/'results.json').write_text(json.dumps(dict(counts=counts,families=families,cases=cases,
        error=error,peak_kib=peak),indent=2))
    if error is None and p==len(cases)==66:
        (logs/'reward.txt').write_text('1.0\n')
def main():
    assert hashlib.sha256(Path('/workspace/core.py').read_bytes()).hexdigest()=='b3b6d7f6e160b764532d605752cce9f8f23790285ae5c21b38f1b81916033c1d'
    signal.signal(signal.SIGUSR1,memory)
    head=launch('spatial',41001)
    tracker=launch('temporal',41002)
    threading.Thread(target=monitor,daemon=True).start()
    readout=Readout().double()
    records=[]
    for r in range(12):
        for k in range(4):
            frames,a,z,bpm,mask=recording(r,k)
            logits=stream(head,frames,(8,8),-40,40)
            features,w=readout(torch.from_numpy(frames),torch.from_numpy(logits))
            w=w.numpy().reshape(-1,64)
            if w.max()>.1600000001: raise ValueError('weight cap')
            pred=stream(tracker,features.numpy(),(2,),[-3,45],[3,150])
            err=pred[125:,0]-z[119:834]
            records.append([(w[mask]*a[mask]**2).sum(1),err[1:]**2,np.diff(err)**2,
                abs(pred[126:,1]-bpm[120:834]),err[1:][~mask[120:834]]**2])
        score(r,records[-4:])
        print(r,[round(c['value'],5) for c in cases[-5:]],flush=True)
    score(12,records)
try:
    main()
except BaseException as exc:
    cases.append(dict(family='interface',name='stream',passed=False))
    save(repr(exc))
else:
    cases.append(dict(family='interface',name='stream',passed=True))
    save()
finally:
    for w in workers:
        w.kill()
        w.wait()
