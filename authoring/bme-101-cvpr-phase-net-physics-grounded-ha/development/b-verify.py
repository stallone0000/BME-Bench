import sys,os,json,hashlib,subprocess,time,threading
from pathlib import Path
sys.path.insert(0,'/tests')
import numpy as np
import torch
from core import Readout
from phantom import stream,REGIMES

metrics = ['interference','pulse','slope','rate','blackout']
limits = [.373,.165,.112,1.40,.294]
pooled = [.341,.138,.071,1.12,.220]
cases,workers = [],[]
peak = 0
stop = threading.Event()
def watch():
    global peak
    while not stop.wait(.15):
        current = 0
        for pid in [os.getpid()]+[p.pid for p in workers]:
            try:
                for line in Path(f'/proc/{pid}/smaps_rollup').read_text().splitlines():
                    if line.startswith('Pss:'):
                        current+=int(line.split()[1])
            except OSError:
                try:
                    current+=int(Path(f'/proc/{pid}/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')//1024
                except OSError:
                    pass
        peak = max(peak,current)
        if peak>3*1024**2:
            for p in workers:
                p.kill()
            return

def call(p,rows,n,low,high):
    data = np.empty((840,n))
    for i,x in enumerate(rows):
        p.stdin.write(x.tobytes())
        p.stdin.flush()
        y = p.stdout.read(n*8)
        if len(y)!=n*8:
            raise ValueError(f'{p.args[-1]} stopped at frame {i} {p.poll()}')
        data[i] = np.frombuffer(y,dtype='d')
    if not (np.isfinite(data).all() and (data>=low).all() and (data<=high).all()):
        raise ValueError(p.args[-1]+' nonfinite or out of range')
    return data

def score(name,rep,readout):
    frames,a,z,b = stream(name,rep)
    logits = call(workers[0],frames,64,-40,40)
    features,w = readout(torch.from_numpy(frames),torch.from_numpy(logits.reshape(-1,8,8)))
    w = w.numpy().reshape(-1,64)
    visible = (frames[...,0]>0).reshape(-1,64)
    assert w.max()<=.1600000001 and np.all(w[~visible]==0), 'regional limit'
    assert np.allclose(w.sum(1),visible.any(1),rtol=0,atol=1e-12)
    out = call(workers[1],features.numpy(),2,[-3,45],[3,150])
    sl = slice(120,834)
    live = visible.any(1)[sl]
    err = out[125:,0]-z[119:834]
    return [(w*a**2).sum(1)[sl][live],err[1:]**2,np.diff(err)**2,
            abs(out[126:,1]-b[sl]),err[1:][~live]**2]

def check(family,metric,ok,**extra):
    cases.append(dict(family=family,name=metric,**{'pass':bool(ok)},**extra))

def compare(name,sets,ceilings):
    for key,vals,cap in zip(metrics,zip(*sets),ceilings):
        v = np.concatenate(vals).mean()
        if key!='rate':
            v = np.sqrt(v)
        check(name,key,v<=cap,value=float(v),limit=cap)

def run():
    digest = 'b3b6d7f6e160b764532d605752cce9f8f23790285ae5c21b38f1b81916033c1d'
    for root in ['/tests','/workspace']:
        assert hashlib.sha256(Path(root,'core.py').read_bytes()).hexdigest()==digest,'modified core'
    for name in ['spatial','temporal']:
        assert Path('/workspace',name+'.py').is_file()
        workers.append(subprocess.Popen([sys.executable,'-IB','/tests/worker.py',name],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL))
    threading.Thread(target=watch,daemon=True).start()
    readout = Readout().double()
    allsets = []
    for name in REGIMES:
        pair = []
        for rep in range(2):
            pair.append(score(name,rep,readout))
            check(name,'interface '+str(rep),True)
        compare(name,pair,limits)
        allsets.extend(pair)
    compare('pooled',allsets,pooled)

try:
    run()
except BaseException as exc:
    check('execution','submission',False,error=type(exc).__name__+' '+str(exc)[:180])
finally:
    stop.set()
    for p in workers:
        p.kill()
        p.wait()
check('resources','memory KiB',0<peak<=3145728,value=peak,limit=3145728)
families = {}
for c in cases:
    f = families.setdefault(c['family'],dict(total=0,passed=0))
    f['total']+=1
    f['passed']+=int(c['pass'])
n = len(cases)
passed = sum(c['pass'] for c in cases)
out = Path(sys.argv[1])
(out/'results.json').write_text(json.dumps(dict(counts={'total':n,'pass':passed,'fail':n-passed},families=families,cases=cases),indent=2,allow_nan=False))
(out/'reward.txt').write_text('1.0\n' if n==passed else '0.0\n')
