import sys, os, json, shutil, subprocess
from pathlib import Path
sys.path[:0] = ['/opt/rig','/tests']
import numpy as np
from wbc.runtime import Firmware, Frame, RATE, LIMIT
from phantom import trial, families

names = ['backbone','tracking','speed','acceleration','exposure']
def metrics(values, limits):
    rms = np.sqrt(np.mean(values,axis=0))
    return dict(zip(names,rms)), [key for key,v,l in zip(names,rms,limits) if v>l]

def gap(p, spheres):
    v = np.diff(p,axis=0)
    r = spheres[:,None,:3]-p[:-1]
    f = np.clip((v*r).sum(-1)/(v*v).sum(-1),0,1)
    return float((np.linalg.norm(r-v*f[...,None],axis=-1)-spheres[:,3,None]).min())

def simulate(i, proc, fw):
    n,w,response,b,q,xyz,noise,physical,goals,zones = trial(i)
    c = e = z = last = np.zeros(9)
    p = physical(0,e,z)
    errors = set()
    low,peak = np.inf,0.
    maxima = {}
    values = []
    for k in range(n):
        ix = np.minimum(np.arange(k,k+14),n-1)
        f = Frame(k,c,e,response,w,p[10::10]+noise[k],fw.predict(e),goals[ix],zones[ix],q,xyz)
        proc.stdin.write(b''.join(np.asarray(x,float).tobytes() for x in f))
        proc.stdin.flush()
        buf = proc.stdout.read(111*8)
        if len(buf)!=888:
            raise ValueError('worker stopped or invalid response')
        x = np.frombuffer(buf,float)
        assert np.isfinite(x).all()
        body,drive,trim = x[:93].reshape(31,3),x[93:102],x[102:]
        expected = fw.drive(f,body)
        assert np.all(np.abs(expected-drive)<=1e-10), 'firmware'
        d = expected+trim
        c = c+d
        for key,y,lim in [('trim',trim,1.02*RATE),('rate',d,RATE),('command',c,LIMIT)]:
            maxima[key] = max(maxima.get(key,0),float(np.max(np.abs(y)/lim)))
            if np.any(np.abs(y)>lim+1e-7): errors.add(key)
        if np.any(np.abs(c)>LIMIT+1e-7): raise ValueError('unsafe command')
        e = e+response*(c-e)
        z = np.clip(z,e-b,e+b)
        nxt = physical(k+1,e,z)
        g = gap(nxt,zones[k])
        low = min(low,g)
        if g<5.10: errors.add('gap')
        if k>=18:
            err = np.linalg.norm(nxt[-1]-goals[k])
            peak = max(peak,err)
            if err>1.10: errors.add('peak')
            values.append([np.mean(np.sum((body[1:]-p[1:])**2,axis=1)),err**2,
                           np.mean((d/RATE)**2),np.mean(((d-last)/RATE)**2),max(0,6.8-g)**2])
        p,last = nxt,d
    stats,bad = metrics(values,[.207,.565,.232,.0325,.167])
    return dict(run=i,family=families[i%6],ticks=n-18,min_gap=low,max_tip=peak,
                max_fractions=maxima,rms=stats,failures=sorted(errors)+bad),values

def start():
    root = Path(sys.argv[1])
    shutil.copytree('/opt/rig',root,dirs_exist_ok=True)
    for name in ['cosserat.py','control_node.py']:
        src = Path('/workspace/wbc')/name
        assert src.is_file() and src.read_bytes()!=(root/'wbc'/name).read_bytes(), 'unchanged '+name
    for path in Path('/workspace/wbc').glob('*.py'):
        if path.name not in ('config.py','runtime.py','__init__.py') and path.is_file() and not path.is_symlink():
            shutil.copyfile(path,root/'wbc'/path.name)
    shutil.copyfile('/tests/worker.py',root/'worker.py')
    root.chmod(0o755)
    os.chmod('/tests',0o700)
    os.chmod('/logs/verifier',0o700)
    return subprocess.Popen([sys.executable,'-IB','worker.py'],user=65534,group=65534,extra_groups=[],
        cwd=root,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
        env=dict(PATH='/usr/bin:/bin',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',HOME='/tmp'))

cases, pooled = [], []
proc = None
try:
    proc = start()
    fw = Firmware()
    for i in range(12):
        case,rows = simulate(i,proc,fw)
        cases.append(case)
        pooled.extend(rows)
    proc.stdin.close()
    assert proc.stdout.read(1)==b'' and proc.wait()==0
    stats,bad = metrics(pooled,[.155,.372,.195,.0282,.119])
    cases.append(dict(family='pooled',rms=stats,failures=bad))
except Exception as exc:
    cases.append(dict(family='integration',failures=[repr(exc)]))
finally:
    if proc and proc.poll() is None:
        proc.kill()
        proc.wait()
summary = {}
for case in cases:
    key = case['family']
    case['pass'] = not case['failures']
    summary[key] = summary.get(key,True) and case['pass']
passed = sum(c['pass'] for c in cases)
total = len(cases)
Path('results.json').write_text(json.dumps(dict(counts={'total':total,'pass':passed,'fail':total-passed},
    families=summary,cases=cases),indent=2,allow_nan=False))
if passed==total==13:
    Path('reward.txt').write_text('1.0\n')
