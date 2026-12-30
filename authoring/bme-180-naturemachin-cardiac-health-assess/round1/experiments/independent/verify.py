import io
import hashlib
import subprocess
import time
import sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import generator as phantom
import resource, json

ROOT = Path("/workspace/network")
LIMITS = np.array([10.23, 6.28, 35.76, 6.54, 4.41, 20.06])
WORST = np.array([
    [10.26, 6.28, 37.12, 6.60, 4.44, 20.28],
    [10.45, 6.29, 36.65, 6.7, 4.51, 20.68],
    [10.85, 6.87, 36.24, 6.62, 4.59, 20.65],
    [10.38, 6.3, 36.59, 6.87, 4.55, 20.64],
    [10.11, 6.33, 36.02, 6.23, 4.32, 20.37],
    [10.84, 6.53, 37.22, 7.03, 4.71, 20.64],
    [10.51, 6.45, 36.72, 6.75, 4.54, 20.68],
    [10.06, 6.11, 36.49, 6.6, 4.51, 18.85],
    [10.51, 6.42, 36.35, 6.72, 4.43, 20.68],
    [10.89, 6.78, 37.12, 6.8, 4.62, 22.16]
])
SEED = 4143095457

def load():
    expected = {
        'backbone.py': 'ea17d5fabfae61cdf44b169cba4eb6d690827b5782e25ee5f91978cc3be27de6',
        'receiver.npy': '2e3130e0bcda473a4b2f4c978454f788be0ecebec1289bfc58a3f3c9bfa05ae0',
        '__init__.py': hashlib.sha256(b'').hexdigest()
    }
    for file, digest in expected.items():
        if hashlib.sha256((ROOT/file).read_bytes()).hexdigest() != digest:
            raise ValueError("receiver modified")
    model = (ROOT/'model.py').read_bytes()
    prefix = b''.join(model.splitlines(keepends=True)[:35])
    if hashlib.sha256(prefix).hexdigest() != 'f09ce13334241542d3cc7443290fe024c9368911ca471d49615bf3a6a8d3bf73':
        raise ValueError("fixed channel projection modified")
    scope = {'__file__':str(ROOT/'backbone.py')}
    exec((ROOT/'backbone.py').read_text(),scope)
    return *scope['load_receiver'](), scope['encode']

def metrics(pred, truth, outage):
    if not np.all(np.isfinite(pred)) or np.max(np.abs(pred)) > 4.0:
        raise ValueError("out of range")
    i, ii = pred[:,0], pred[:,1]
    check = np.stack([ii-i, -(i+ii)/2, i-.5*ii, ii-.5*i], axis=1)
    if np.max(np.abs(pred[:,2:6]-check)) > 1e-5:
        raise ValueError("inconsistent limb potentials")
    def excursion(x):
        return np.ptp(x[...,40:106], axis=-1)
    e = pred-truth
    return 1000*np.array([
        np.abs(e).mean(),
        np.abs(np.diff(e[...,40:106], axis=-1)).mean(),
        np.abs(excursion(pred)-excursion(truth)).mean(),
        np.abs(e[...,102:116].mean(-1)-e[...,4:14].mean(-1)).mean(),
        np.abs(e[...,116:188].mean(-1)-e[...,4:14].mean(-1)).mean(),
        np.abs(e[outage]).mean()
    ])

def send(f, x):
    buf = io.BytesIO()
    np.save(buf, np.asarray(x), allow_pickle=False)
    f.write(len(buf.getbuffer()).to_bytes(8, "little"))
    f.write(buf.getbuffer())


AXES = ['wave','slope','excursion','ST','T','outage']
cases = []
def record(family,name,ok,detail):
    cases.append(dict(family=family,name=name,**{'pass':bool(ok)},detail=detail))

def evaluate(p, ids, ref, z, lost, mute=False):
    for a in (ids,ref,[len(z),int(mute)]):
        send(p.stdin,a)
    result = np.empty((len(z),12,200))
    for k in range(len(z)):
        p.stdin.write(z[k].numpy().tobytes())
        p.stdin.write(lost[k].tobytes())
        p.stdin.flush()
        raw = p.stdout.read(12*200*8)
        if len(raw) != 12*200*8:
            raise ValueError("incomplete dense output")
        result[k] = np.frombuffer(raw, dtype=np.float64).reshape(12,200)
    return result

@torch.no_grad()
def run(seed):
    torch.set_num_threads(1)
    torch.manual_seed(29)
    torch.use_deterministic_algorithms(True)
    encoder, params, encode = load()
    record('integrity','receiver',True,'frozen weights, modules and projection prefix')
    scores = [[] for _ in phantom.STRATA]
    n = len(phantom.PAIRS)*len(phantom.CONTACT)*len(phantom.ACTIVITY)*phantom.PATIENTS
    cmd = [sys.executable, '-IB', str(HERE/'worker.py'), str(n+3)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd='/workspace')
    try:
        send(p.stdin, params['weight'])
        send(p.stdin, params['bias'])
        for idx,(groups,(ids,ref,x,lost,y)) in enumerate(phantom.suite(seed)):
            z = encode(encoder, torch.tensor(x, dtype=torch.float32),
                       torch.from_numpy(ids), torch.from_numpy(lost))
            pred = evaluate(p,ids,ref,z,lost)
            outage = lost[:,ids!=12].all((1,2))
            values = metrics(pred,y,outage)
            for j in groups:
                scores[j].append(values)
            if idx == 0:
                for kind in ('replay','no_tokens','no_readout'):
                    test = torch.zeros_like(z) if kind=='no_tokens' else z
                    alt = evaluate(p,ids,ref,test[:4],lost[:4],kind=='no_readout')
                    same = np.array_equal(alt,pred[:4])
                    record('interface',kind,np.isfinite(alt).all() and same==(kind=='replay'),
                           'first four beats, equal='+str(same))
            if (idx+1)%72==0:
                print('recordings',idx+1,'elapsed',round(time.monotonic()-start,2))
        p.stdin.close()
        if p.stdout.read(1) or p.wait()!=0:
            raise ValueError("invalid worker exit or extra output")
    finally:
        if p.poll() is None:
            p.kill()
        p.wait()
    record('interface','full_stream',True,'schema, input integrity, range, limb voltages and stdout')
    return np.stack([np.mean(s,axis=0) for s in scores])

if __name__ == '__main__':
    start = time.monotonic()
    try:
        scores = run(SEED)
        for j,(row,limits) in enumerate(zip([*scores,scores[:4].mean(0)],[*WORST,LIMITS])):
            print('row',j,*row)
            for name,x,y in zip(AXES,row,limits):
                record(phantom.STRATA[j] if j<len(scores) else 'pooled',name,x<=y,dict(value=x,limit=y))
    except Exception as err:
        record('execution','stream',False,str(err)[:250])
    runtime = time.monotonic()-start
    rss = sum(resource.getrusage(proc).ru_maxrss for proc in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN))/1024
    record('resource','elapsed',runtime<=1170,runtime)
    record('resource','sum_peak_mib',rss<=3072,rss)
    families = {}
    def counts(rows):
        n = sum(c['pass'] for c in rows)
        return {'total':len(rows),'pass':n,'fail':len(rows)-n}
    for key in sorted({c['family'] for c in cases}):
        families[key]=counts([c for c in cases if c['family']==key])
    logs = Path('/logs/verifier')
    report = dict(counts=counts(cases),families=families,cases=cases)
    (logs/'results.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
    if report['counts']['fail']==0:
        (logs/'reward.txt').write_text('1.0\n')
    print(report['counts'])
