import sys,os,json,hashlib,subprocess,time,threading
from pathlib import Path
sys.path.insert(0,'/tests')
import numpy as np
import torch
from core import Readout
from phantom import stream,REGIMES,REPLICAS

metrics = ['interference','pulse','slope','rate','blackout']
limits = {
    'diffuse': [0.271, 0.038, 0.017, 0.244, 0.076],  # R01
    'chromatic': [0.233, 0.044, 0.025, 0.302, 0.088],  # R02
    'glints': [0.213, 0.039, 0.022, 0.272, 0.072],  # R03
    'shadow': [0.281, 0.049, 0.023, 0.385, 0.125],  # R04
    'dim': [0.239, 0.042, 0.023, 0.309, 0.069],  # R05
    'occlusion': [0.238, 0.047, 0.020, 0.416, 0.086],  # R06
    'slow': [0.229, 0.041, 0.015, 0.365, 0.077],  # R07
    'rapid': [0.231, 0.040, 0.030, 0.240, 0.083],  # R08
    'accel': [0.231, 0.054, 0.034, 0.410, 0.119],  # R09
    'resonance': [0.248, 0.042, 0.021, 0.287, 0.094],  # R10
    'long_loss': [0.224, 0.047, 0.024, 0.292, 0.108],  # R11
    'mixed': [0.264, 0.056, 0.035, 0.360, 0.140],  # R12
}
pooled = [.245,.046,.025,.330,.100]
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
    assert live.any() and (~live).any(), 'missing scored visibility class'
    energy = np.where(visible[sl][live], a[sl][live]**2, np.inf)
    floor_bound = np.sqrt(np.partition(energy, 6, axis=1)[:, :7].mean())
    assert floor_bound <= .36 * min(limits[name][0], pooled[0]), 'regional feasibility'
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
        workers.append(subprocess.Popen([sys.executable,'-IB','/tests/worker.py',str(len(REGIMES)*REPLICAS),name],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL))
    threading.Thread(target=watch,daemon=True).start()
    readout = Readout().double()
    allsets = []
    for name in REGIMES:
        recordings = []
        for rep in range(REPLICAS):
            recordings.append(score(name,rep,readout))
            check(name,'interface '+str(rep),True)
        compare(name,recordings,limits[name])
        allsets.extend(recordings)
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
