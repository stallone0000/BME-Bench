import sys, time, subprocess, os, signal, json, hashlib
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
sys.path.insert(0,'/tests')
from phantom import generate, REGIMES

stage = Path(sys.argv[1])
logs = Path('/logs/verifier')
fixed = {
    'driver.py':'34ebbcb7451cd5ebc2527a846bd2a16b32ba6966a57ab5f39d7c757ba43fc23d',
    'heart.obj':'75af54c0c5f1f0aae087067fef191a5aff1e77996c356e673651a484b54bfaef',
    'model/__init__.py':'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
    'model/geometry.py':'461dbdc006ddc427168e7b1e2931deac69c068d15dd2c6ffa6c8ce8b7122be02'}
hooks = {
    'model/networks.py':'feb21b2a7845aa6495a2ff38723116f1c80025f512690a1435e866791d9ccbb4',
    'model/mesh_operations.py':'7779b544ccb7691cb4607b1b49c0e1bc8083237f6520389a3813ebb966a541ee'}
axes = ['coarse','normal','tail','strain','jerk','pump']
limits = np.array([.380,.076,.267,.00680,.120,.308])
means = np.array([.342,.043,.171,.00405,.081,.140])
cases = [dict(name=k,**{'pass':False}) for k in REGIMES]
report = dict(cases=cases)
families = report['families'] = dict(submission=False,execution=False,pooled=False)
def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def rms(a):
    return np.sqrt(np.mean(a*a))

def geometry(x,u,f):
    def area(y):
        a,b,c = (y[...,j,:] for j in f.T)
        return np.cross(b-a,c-a)
    A,B = area(x),area(x+u)
    return [np.linalg.norm(u,axis=2).max(), ((A*B).sum(-1)/(A*A).sum(-1)).min(),
            (np.linalg.norm(B,axis=-1)/np.linalg.norm(A,axis=-1)).max()]

def within_bounds(g):
    return bool(((g[:,0]<=23.5)&(g[:,1]>=.30)&(g[:,2]<=1.35)).all())


def score(mesh,data,v,c,u):
    _,lab,lo,hi,_,edges = mesh
    x = data['xyz']
    n = len(c[0])
    g = np.array([geometry(x[:n],c,lo),geometry(x,u,hi)])
    e = u-v
    def length(y):
        return np.linalg.norm(y[...,edges[:,0],:]-y[...,edges[:,1],:],axis=-1)
    def pump(k):
        def vol(y):
            return ConvexHull(y[lab==k]).volume
        return 100*abs(vol(x+u[-1])-vol(x+v[-1]))/vol(x)
    m = np.array([rms(np.linalg.norm(c-v[:,:n],axis=2)),
                  rms((e*data['normal']).sum(2)),
                  np.quantile(np.linalg.norm(e,axis=2),.95,method='linear'),
                  rms((length(x+u)-length(x+v))/length(x)),
                  rms(np.linalg.norm(np.diff(np.concatenate([np.zeros_like(e[:1]),e]),n=3,axis=0),axis=2)),
                  max(pump(0),pump(1))])
    check(np.isfinite(m).all() and np.isfinite(g).all(),'nonfinite score')
    return m,g

def memory():
    # Sum proportional resident memory across this private container.
    total = 0
    for f in Path('/proc').glob('[0-9]*/smaps_rollup'):
        try:
            total += int(f.read_text().split('\nPss:')[1].split()[0])
        except (OSError,IndexError):
            continue
    report['peak_sample_kib'] = max(total,report.get('peak_sample_kib',0))
    check(total<=3*1024**2,'memory exceeded')

def evaluate():
    (stage/'model').mkdir()
    changed = []
    for name,h in {**fixed,**hooks}.items():
        src = Path('/workspace')/name
        check(src.is_file() and src.resolve()==src,'invalid path '+name)
        raw = src.read_bytes()
        same = hashlib.sha256(raw).hexdigest()==h
        if name in fixed:
            check(same,'modified '+name)
        elif not same:
            changed.append(name)
        (stage/name).write_bytes(raw)
    report['changed']=changed
    families['submission']=len(changed)==2
    sys.path.insert(0,str(stage))
    from model.geometry import rest_mesh
    mesh = rest_mesh()
    proc = subprocess.Popen([sys.executable,'-IB','/tests/worker.py'],cwd=stage,
                            stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,start_new_session=True)
    elapsed = 0.
    scores = []
    try:
        for i,item in enumerate(cases):
            data,v = generate(i,mesh)
            n = data['phase'].shape[1]
            x = data['xyz']
            reference = np.array([geometry(x[:n],v[:,:n],mesh[2]),geometry(x,v,mesh[3])])
            check(within_bounds(reference),'invalid reference geometry')
            np.savez(stage/'input.npz',**data)
            start = time.monotonic()
            proc.stdin.write(b'run\n')
            proc.stdin.flush()
            while not (stage/'done').exists():
                check(proc.poll() is None,'inference crashed')
                check(time.monotonic()-start+elapsed<500,'timeout')
                memory()
                time.sleep(.05)
            elapsed += time.monotonic()-start
            check(elapsed<=500,'timeout')
            (stage/'done').unlink()
            with np.load(stage/'output.npz',allow_pickle=False) as result:
                c,u = result['coarse'],result['dense']
            (stage/'output.npz').unlink()
            check(c.shape==data['phase'].shape and u.shape==v.shape and
                  all(y.dtype==np.float64 and np.isfinite(y).all() for y in (c,u)),'invalid arrays')
            m,g = score(mesh,data,v,c,u)
            memory()
            scores.append(m)
            safe = within_bounds(g)
            item.update(metrics=dict(zip(axes,m.tolist())),geometry=g.tolist(),safe=safe)
            item['pass']=safe and bool((m<=limits).all())
        proc.stdin.close()
        check(proc.wait(timeout=10)==0,'worker exit')
        report['inference_sec']=elapsed
        families['execution']=True
        avg = np.mean(scores,axis=0)
        report['means']=dict(zip(axes,avg.tolist()))
        families['pooled']=bool((avg<=means).all())
    finally:
        try:
            os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()

try:
    evaluate()
except Exception as exc:
    report['error']=str(exc)[:300]
families.update({c['name']:c['pass'] for c in cases})
passed=sum(c['pass'] for c in cases)
report['counts']={'total':len(cases),'pass':passed,'fail':len(cases)-passed}
(logs/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
(logs/'reward.txt').write_text('1.0\n' if all(families.values()) else '0.0\n')
