import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from bench import C,N,REGIMES,packet,np

log=Path('/logs/verifier')
pool=np.array([0.00076, 0.047, 1.48, 0.042, 0.085, 0.47])
limits=np.array([0.00128, 0.058, 2.60, 0.057, 0.095, 0.70])
caps=np.array([0.26, 0.58, 2.16])
cases=[]
families={}
peak=0
def check(name,ok,**data):
    cases.append(dict(name=name,**{'pass':bool(ok)},**data))
    families[name]=bool(ok)

def integrity():
    root=Path('/workspace')
    for path,digest in [
        ('camera.py','9ab7261f059b443c82f713f94c6c4e3da1a4a3ff245d6d7f1d49c0201335f251'),
        ('MyLoss.py','4c361657d7b16e1694d9adbecf6635d04de4a0bd021248d495059cffa3d6b6ba'),
        ('MoE/Lora.py','81706b066cde579530ff8765fdf775902442db1d1d615563ea97124784580b00')]:
        content=(root/path).read_bytes()
        if path.startswith('MoE'):
            content=content[:content.index(b'    def recover(')]
        if hashlib.sha256(content).hexdigest()!=digest:
            raise ValueError(path)

def monitor(proc):
    global peak
    while proc.poll() is None:
        total=0
        for path in Path('/proc').glob('[0-9]*/statm'):
            try:
                total+=int(path.read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except (OSError,IndexError):
                continue
        peak=max(peak,total)
        if peak>=3*1024**3:
            proc.kill()
            return
        time.sleep(.05)

def evaluate(proc,inputs):
    proc.stdin.write(b''.join(x.tobytes() for x in inputs))
    proc.stdin.flush()
    n=int.from_bytes(proc.stdout.read(1),'little')
    if not 2<=n<=225:
        raise ValueError('worker protocol or beat count')
    data=np.frombuffer(proc.stdout.read(8*(3*N+n+63)),dtype='d')
    rgb,b,h=np.split(data,[3*N,3*N+n])
    return rgb.reshape(3,N),b,h.reshape(3,21)

def inside(x):
    return (x>=60)&(x<N-60)

def score(out,label):
    rgb,b,h=out
    ref,beats,target=label
    trim=np.s_[:,60:-60]
    if not (all(np.isfinite(x).all() for x in out) and abs(rgb).max()<=.08 and
            rgb[1].std()>1e-6 and rgb[1,60:-60].std()>0 and
            b[0]>=0 and b[-1]<N and np.diff(b).min()>=8 and inside(b).any() and
            np.all(h.min(1)>=[38,9,80]) and np.all(h.max(1)<=[180,24,100])):
        raise ValueError('hard validity')
    u,v=[(x-x.mean())/x.std() for x in (rgb[1,60:-60],ref[1,60:-60])]
    norm=np.linalg.norm
    wave=1-u@v/(norm(u)*norm(v)+.001)
    optical=norm((rgb-ref)[trim])/norm(ref[trim])
    def distance(x,y):
        return np.minimum(400,abs(x[inside(x),None]-y).min(1)*1000/30).mean()
    crest=(distance(b,beats)+distance(beats,b))/2
    e=abs(h-target)
    return np.r_[wave,optical,crest,e.mean(1)],e.max(1)

def suite(proc):
    means=[]
    worst=[]
    for name in REGIMES:
        rows=[]
        for i in range(5):
            inputs,labels=packet(name,i)
            out=evaluate(proc,inputs)
            if not means and i==0:
                first=out
            metrics,maxima=score(out,labels)
            rows.append(metrics)
            worst.append(maxima)
            check(name+'/'+str(i),np.all(maxima<=caps),errors=metrics.tolist(),maxima=maxima.tolist())
        mean=np.mean(rows,0)
        means.append(mean)
        check(name,np.all(mean<=limits),errors=mean.tolist())
    again=evaluate(proc,packet(next(iter(REGIMES)),0)[0])
    check('repeat',all(np.array_equal(x,y) for x,y in zip(first,again)))
    avg=np.mean(means,0)
    check('pool',np.all(avg<=pool),errors=avg.tolist(),worst=np.max(means,0).tolist(),centers=np.max(worst,0).tolist())
    proc.stdin.close()
    check('exit',proc.stdout.read()==b'' and proc.wait()==0)

start=time.monotonic()
try:
    integrity()
    check('frozen',True)
    proc=subprocess.Popen([sys.executable,'-IB','/tests/worker.py'],cwd='/workspace',
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    threading.Thread(target=monitor,args=(proc,),daemon=True).start()
    try:
        suite(proc)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
except Exception as exc:
    check('execution',False,detail=str(exc)[:200])
check('memory',0<peak<3*1024**3,peak_bytes=peak)
p=sum(c['pass'] for c in cases)
counts={'total':len(cases),'pass':p,'fail':len(cases)-p}
(log/'results.json').write_text(json.dumps(dict(counts=counts,families=families,cases=cases,
                                                seconds=time.monotonic()-start),allow_nan=False))
(log/'reward.txt').write_text('1.0\n' if p==len(cases) else '0.0\n')
