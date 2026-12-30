import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from phantom import C,N,REGIMES,packet

axes = ['wave','optical','crest','hr','rr','sat']
limits = np.array([[.00076,.047,1.48,.042,.085,.47],
                   [.00128,.058,2.60,.057,.095,.70]])
caps = np.array([.26,.58,2.16])
logs = Path('/logs/verifier')
temp = Path(sys.argv[1])
cases = []
families = {}
start = time.monotonic()

def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def score(out, truth):
    rgb,beats,*heads = out
    ref,peaks,target = truth
    check(all(x.dtype==np.float64 and np.isfinite(x).all() for x in out),'dtype or finite')
    check(rgb.shape==(3,N) and abs(rgb).max()<=.08 and rgb[1].std()>1e-6,'rgb')
    trim = slice(60,-60)
    check(rgb[1,trim].std()>0,'variance')
    check(beats.ndim==1 and 2<=len(beats)<=N//8 and beats[0]>=0 and beats[-1]<N
          and np.all(np.diff(beats)>=8),'beats')
    check(len(heads)==3 and all(x.shape==C.shape and x.min()>=lo and x.max()<=hi
          for x,lo,hi in zip(heads,[38,9,80],[180,24,100])),'tracks')
    def directional(x,y):
        x = x[(x>=60)&(x<N-60)]
        check(len(x)>0,'no interior beat')
        return np.minimum(abs(x[:,None]-y).min(1)*(1000/30),400).mean()
    crest = .5*(directional(beats,peaks)+directional(peaks,beats))
    def std(x):
        x = x[1,trim]
        return (x-x.mean())/x.std()
    a,b = std(rgb),std(ref)
    norm = np.linalg.norm
    wave = 1-a@b/(norm(a)*norm(b)+.001)
    optical = norm(rgb[:,trim]-ref[:,trim])/norm(ref[:,trim])
    delta = abs(np.array(heads)-target)
    return np.r_[wave,optical,crest,delta.mean(1)],delta.max(1)

def evaluate(i,j):
    inputs,truth = packet(i,j)
    for k,x in enumerate(inputs):
        np.save(temp/f'{k}',x,allow_pickle=False)
        (temp/f'out{k}.npy').unlink(missing_ok=True)
    proc.stdin.write(f'{803+5*i+j}\n')
    proc.stdin.flush()
    check(proc.stdout.readline(20)=='done\n','worker failed or invalid stdout')
    out = [np.load(temp/f'out{k}.npy',allow_pickle=False) for k in range(5)]
    errors,maximum = score(out,truth)
    return out,errors,maximum

def record(name,ok,**fields):
    cases.append(dict(name=name,passed=bool(ok),**fields))

def metrics(values):
    return dict(zip(axes,values.tolist()))

def run():
    scores = []
    for i,name in enumerate(REGIMES):
        group = []
        for j in range(5):
            out,errors,maximum = evaluate(i,j)
            if (i,j)==(3,2):
                saved = out
            group.append(errors)
            record(f'{name}/{j}',np.all(maximum<=caps),errors=metrics(errors),max_center=maximum.tolist())
        avg = np.mean(group,0)
        scores.append(avg)
        ok = np.all(avg<=limits[1]) and all(c['passed'] for c in cases[-5:])
        families[name] = dict(passed=bool(ok),errors=metrics(avg))
        record(name,ok)
    pooled = np.mean(scores,0)
    record('pooled',np.all(pooled<=limits[0]),errors=metrics(pooled))
    repeated = evaluate(3,2)[0]
    record('repeat',all(np.array_equal(a,b) for a,b in zip(saved,repeated)))
    proc.stdin.close()
    check(proc.wait()==0 and not proc.stdout.read(1),'worker exit')
    peak = int(Path('/sys/fs/cgroup/memory.peak').read_text())
    record('memory',peak<3*1024**3,bytes=peak)

proc = subprocess.Popen([sys.executable,'-I','-B','-X',f'pycache_prefix={temp}/cache',
                         '/tests/worker.py',str(temp)],cwd='/workspace',
                        stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
try:
    run()
except Exception as exc:
    record('execution',False,error=str(exc)[:250])
finally:
    if proc.poll() is None:
        proc.kill()
        proc.wait()
passed = sum(c['passed'] for c in cases)
report = dict(counts={'total':len(cases),'pass':passed,'fail':len(cases)-passed},
              families=families,cases=cases,seconds=time.monotonic()-start)
(logs/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False))
if passed==len(cases)==75:
    (logs/'reward.txt').write_text('1.0\n')
