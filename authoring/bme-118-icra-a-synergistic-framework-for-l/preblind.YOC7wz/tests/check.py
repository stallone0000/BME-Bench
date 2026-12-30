import os, sys, subprocess, signal, json, shutil, traceback
from pathlib import Path
sys.path[:0] = ['/tests', str(Path('plant').resolve())]
import numpy as np
from wbc.runtime import Frame, Firmware, LIMIT, RATE
from wbc.cosserat import CosseratRobot
from motion import scenario, families

cases = []
def record(group, name, passed, **details):
    cases.append(dict(family=group,name=name,**{'pass':bool(passed)},**details))

def gap(p, spheres):
    v = np.diff(p,axis=0)
    w = spheres[:,None,:3]-p[None,:-1]
    t = ((v*w).sum(-1)/(v*v).sum(-1)).clip(0,1)
    return (np.linalg.norm(w-t[:,:,None]*v,axis=-1)-spheres[:,3,None]).min()

def update(f):
    worker.stdin.write(np.concatenate([np.ravel(x) for x in f]).astype(float).tobytes())
    worker.stdin.flush()
    ans = np.frombuffer(worker.stdout.read(111*8),float)
    if ans.size != 111 or not np.isfinite(ans).all():
        raise ValueError('invalid worker response')
    B = ans[:93].reshape(31,3)
    drive = fw.drive(f,B)
    if not np.allclose(drive,ans[-9:],rtol=0,atol=1e-10):
        raise ValueError('firmware mismatch')
    return B,ans[93:102],drive

metrics = ['backbone','tracking','speed','acceleration','exposure']
def rms(group,name,samples,limits):
    for key,value,bound in zip(metrics,np.sqrt(np.mean(samples,axis=0)),limits):
        record(group,name+key,value<=bound,value=value,limit=bound)

def run(i):
    n,weight,rate,gain,b,q,noise,live,load,goals,zones = scenario(i)
    group = families[i]
    prefix = str(i)+'/'
    robot = CosseratRobot.real()
    def shape(e,z,F):
        robot.set_loads((*F,-weight),(0,0,-1))
        return robot.shape(gain*(.45*e+.55*z)*.001)*1000
    bench = shape(q,np.clip(0,q-b,q+b),(0,0))[:,10::10]+noise
    c = e = z = prev = np.zeros(9)
    p = shape(e,z,load[0])[0]
    stats, bounds = [], []
    utilization = np.zeros(3)
    for k in range(n):
        idx = np.minimum(k+np.arange(14),n-1)
        frame = Frame(k,c,e,rate,weight,p[10::10]+live[k],fw.predict(e),
                      goals[idx],zones[idx],q,bench)
        B,trim,drive = update(frame)
        d = drive+trim
        c = c+d
        utilization = np.maximum(utilization, [max(abs(c)/LIMIT),max(abs(d)/RATE),max(abs(trim)/(1.02*RATE))])
        if np.any(abs(c)>LIMIT+1e-7) or np.any(abs(d)>RATE+1e-7) or np.any(abs(trim)>1.02*RATE+1e-7):
            record(group,prefix+'actuation',False,tick=k)
            return None
        e = e+rate*(c-e)
        z = np.clip(z,e-b,e+b)
        post = shape(e,z,load[k+1])[0]
        G = gap(post,zones[k])
        err = np.linalg.norm(post[-1]-goals[k])
        bounds.append([G,err])
        if k>=18:
            stats.append([np.mean(np.sum((B[1:]-p[1:])**2,axis=1)),err**2,
                          np.mean((d/RATE)**2),np.mean(((d-prev)/RATE)**2),max(0,6.8-G)**2])
        p,prev = post,d
    clearance = min(row[0] for row in bounds)
    peak = max(row[1] for row in bounds[18:])
    record(group,prefix+'actuation',True,utilization=utilization.tolist())
    record(group,prefix+'gap',clearance>=5.10,value=clearance,limit=5.10)
    record(group,prefix+'peak',peak<=1.10,value=peak,limit=1.10)
    rms(group,prefix,stats,[.207,.565,.232,.0325,.167])
    return stats

def guard(*args):
    raise TimeoutError()
worker = None
try:
    src = Path('/workspace/wbc')
    dst = Path('client/wbc')
    for file in src.glob('*.py'):
        if file.name in ('config.py','runtime.py','__init__.py'):
            continue
        if file.is_symlink() or not file.is_file():
            raise ValueError('regular sources only')
        shutil.copyfile(file,dst/file.name)
        (dst/file.name).chmod(0o644)
    for name in ('cosserat.py','control_node.py'):
        record('integration',name,(dst/name).read_bytes()!=(Path('plant/wbc')/name).read_bytes())
    signal.signal(signal.SIGALRM,guard)
    signal.alarm(560)
    fw = Firmware()
    worker = subprocess.Popen([sys.executable,'-IB','client.py'],cwd='client',user=65534,group=65534,
        extra_groups=[],start_new_session=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,env=dict(PATH='/usr/bin:/bin',HOME='/tmp',OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1',OMP_NUM_THREADS='1'))
    runs = [run(i) for i in range(12)]
    worker.stdin.close()
    record('integration','worker',not worker.stdout.read(1) and worker.wait()==0)
    if all(runs):
        rms('pooled','',np.concatenate(runs),[.155,.372,.195,.0282,.119])
    else:
        record('pooled','complete',False)
except BaseException as exc:
    traceback.print_exc()
    record('integration',type(exc).__name__,False)
finally:
    signal.alarm(0)
    if worker:
        try: os.killpg(worker.pid,signal.SIGKILL)
        except ProcessLookupError: pass
        worker.wait()

def counts(rows):
    n = sum(x['pass'] for x in rows)
    return {'total':len(rows),'pass':n,'fail':len(rows)-n}
summary = counts(cases)
groups = {g:counts([x for x in cases if x['family']==g]) for g in families+['integration','pooled']}
log = Path('/logs/verifier')
(log/'results.json').write_text(json.dumps(dict(counts=summary,families=groups,cases=cases),allow_nan=False,indent=2))
(log/'reward.txt').write_text('0.0\n' if summary['fail'] else '1.0\n')
print(summary)
