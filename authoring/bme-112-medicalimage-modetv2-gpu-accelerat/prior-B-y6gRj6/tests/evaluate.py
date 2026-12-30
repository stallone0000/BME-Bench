import sys, os, json, signal, subprocess
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
sys.path.insert(0,'/tests')
from cases import PLAN, make

AXES = ['rms','tail','volume','cycle','bend']
MEAN = [.108,.158,.0083,.000405,.00224]
MAX = [.167,.251,.0154,.00048,.00470]

def jac(u):
    deriv = np.stack(np.gradient(u,axis=(2,3,4)),axis=2)
    return np.linalg.det(np.moveaxis(deriv,(1,2),(-2,-1))+np.eye(3))

def metrics(u,t,labels,pitch):
    grid = np.indices(labels.shape[1:])
    m = labels>0
    edge = np.zeros_like(m)
    for j,n in enumerate(grid.shape[1:]):
        dst = grid[j]+t[:,j]
        m &= (dst>=1)&(dst<=n-2)
        for d in (-1,1):
            other = np.roll(labels,d,j+1)
            sl = [slice(None)]*4
            sl[j+1] = 0 if d==1 else -1
            other[tuple(sl)] = 0
            edge |= (other!=0)&(other!=labels)
    s = np.array(pitch)[None,:,None,None,None]
    err2 = (((u-t)*s)**2).sum(1)
    det = jac(u)
    logerr = abs(np.log(det.clip(1e-12))-np.log(jac(t).clip(1e-12)))
    cycle = u.copy()
    bend = []
    for i in range(2):
        for j in range(3):
            cycle[i,j] += map_coordinates(u[1-i,j],grid+u[i],order=1,mode='nearest')
            bend.append(np.mean((np.diff(u[i],2,axis=j+1)*s[0]/pitch[j]**2)**2))
    values = [np.sqrt(err2[m].mean()),np.percentile(np.sqrt(err2[m&edge]),95),
              logerr[m].mean(),np.sqrt(((cycle*s)**2).sum(1)[m].mean()),np.sqrt(np.mean(bend))]
    return np.array(values),float(det.min())

def run(root):
    pitches = []
    for i in range(len(PLAN)):
        pair,pitch,_,_ = make(i)
        np.save(root/f'i{i}',pair)
        pitches.append(pitch)
    (root/'pitch').write_text(json.dumps(pitches))
    proc = subprocess.Popen([sys.executable,'-IB','/tests/worker.py',str(root)],
                            cwd='/workspace',start_new_session=True)
    try:
        rc = proc.wait(timeout=510)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid,signal.SIGKILL)
        proc.wait()
        raise
    if rc:
        raise RuntimeError(f'inference exit {rc}')
    gpu,rss = json.loads((root/'memory').read_text())
    record('resources',0<=gpu<=2**31 and 0<rss and gpu+rss<=3*2**30,gpu=gpu,rss=rss)
    scores = []
    for i,(name,rep) in enumerate(PLAN):
        _,pitch,t,labels = make(i)
        path = root/f'o{i}'
        if path.stat().st_size != t.size*4:
            raise ValueError('incorrect field length')
        u = np.fromfile(path,np.float32).reshape(t.shape).astype(float)
        if not np.isfinite(u).all():
            raise ValueError('nonfinite field')
        values,minimum = metrics(u,t,labels,pitch)
        scores.append(values)
        check(name,values,MAX,rep=rep,min_det=minimum)
    check('mean',np.mean(scores,axis=0),MEAN)

rows = []
def record(name,ok,**kwargs):
    rows.append(dict(family=name,**{'pass':bool(ok)},**kwargs))

def check(name,values,limits,**kwargs):
    failed = [key for key,x,y in zip(AXES,values,limits) if not x<=y]
    if kwargs.get('min_det',1)<=0:
        failed.append('jacobian')
    record(name,not failed,failed=failed,scores=dict(zip(AXES,values.tolist())),**kwargs)

if __name__=='__main__':
    try:
        run(Path(sys.argv[1]))
    except Exception as exc:
        record('execution',False,error=str(exc)[:300])
    families = {}
    for row in rows:
        f = row['family']
        families[f] = families.get(f,True) and row['pass']
    p = sum(row['pass'] for row in rows)
    counts = {'total':len(rows),'pass':p,'fail':len(rows)-p}
    report = dict(counts=counts,families=families,cases=rows)
    Path('results.json').write_text(json.dumps(report,allow_nan=False,indent=2))
    if p==len(rows)==len(PLAN)+2:
        Path('reward.txt').write_text('1.0\n')
