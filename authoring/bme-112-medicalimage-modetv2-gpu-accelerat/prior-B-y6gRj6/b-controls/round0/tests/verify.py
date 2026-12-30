import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from scipy.ndimage import map_coordinates

sys.path.insert(0,'/tests')
from anatomy import CASES, subject

names = ['tissue','interface','volume','cycle','bend']
means = np.array([.190,.320,.046,.0072,.0185])
caps = np.array([.300,.490,.068,.0125,.0260])


def jacobian(v):
    matrix = np.stack([np.stack(np.gradient(c,axis=(1,2,3)),axis=-1)
                       for c in v.transpose(1,0,2,3,4)],axis=-2)
    return np.linalg.det(matrix+np.eye(3))


def measure(u, spacing, t, labels):
    shape = labels.shape[1:]
    grid = np.indices(shape)
    valid = labels!=0
    edge = np.zeros_like(valid)
    for j,n in enumerate(shape):
        dst = grid[j]+t[:,j]
        valid &= (dst>=1)&(dst<=n-2)
        lo,hi = [slice(None)]*4,[slice(None)]*4
        lo[j+1],hi[j+1] = slice(None,-1),slice(1,None)
        a,b = labels[tuple(lo)],labels[tuple(hi)]
        different = (a!=b)&(a!=0)&(b!=0)
        edge[tuple(lo)] |= different
        edge[tuple(hi)] |= different
    s = np.array(spacing)[:,None,None,None]
    error = np.linalg.norm((u-t)*s,axis=1)
    det,ref = jacobian(u),jacobian(t)
    assert ref.min()>0 and (valid&edge).any()
    volume = abs(np.log(det[valid].clip(1e-12))-np.log(ref[valid].clip(1e-12)))
    residual = u.copy()
    for i in range(2):
        for j in range(3):
            residual[i,j] += map_coordinates(u[1-i,j],grid+u[i],order=1,mode='nearest')
    cycle2 = np.sum((residual*s)**2,axis=1)
    bend2 = [np.mean((np.diff(field*s,n=2,axis=j+1)/pitch**2)**2)
             for field in u for j,pitch in enumerate(spacing)]
    return np.array([np.sqrt(np.mean(error[valid]**2)),
                     np.quantile(error[valid&edge],.95,method='linear'),volume.mean(),
                     np.sqrt(cycle2[valid].mean()),np.sqrt(np.mean(bend2))]),float(det.min())


def main(directory):
    refs,pitches = [],[]
    for i in range(len(CASES)):
        pair,pitch,t,labels = subject(i)
        np.save(directory/f'{i}.npy',pair)
        refs.append((pitch,t,labels))
        pitches.append(pitch)
    (directory/'pitch').write_text(json.dumps(pitches))
    try:
        rc = subprocess.run([sys.executable,'-I','-B','-X',f'pycache_prefix={directory}/cache',
                             '/tests/worker.py',str(directory)],timeout=510).returncode
    except subprocess.TimeoutExpired:
        rc = 'timeout'
    cases,values = [],[]
    for i,(pitch,t,labels) in enumerate(refs):
        row = dict(id=i,family=CASES[i][0],passed=False)
        cases.append(row)
        try:
            peak,rss,calls = json.loads((directory/f'{i}.stats').read_text())
            path = directory/f'{i}.raw'
            if path.stat().st_size != t.size*4:
                raise ValueError('field length')
            u = np.fromfile(path,'<f4').reshape(t.shape).astype(float)
            if not np.isfinite(u).all():
                raise ValueError('nonfinite')
            scores,minimum = measure(u,pitch,t,labels)
            values.append(scores)
            failures = [n for n,x,y in zip(names,scores,caps) if not x<=y]
            if not minimum>0:
                failures.append('jacobian')
            if not (0<peak<=2**31 and 0<rss and rss+peak<=3*2**30):
                failures.append('memory')
            if calls < 13*(i+1):
                failures.append('matcher')
            row.update(scores=dict(zip(names,scores)),min_det=minimum,reserved=peak,
                       rss=rss,launches=calls,failed=failures,passed=not failures)
        except Exception as exc:
            row['error']=type(exc).__name__
    aggregate = dict(id='mean',family='aggregate',passed=False,exit=rc)
    if len(values)==len(CASES):
        scores=np.mean(values,axis=0)
        aggregate.update(scores=dict(zip(names,scores)),passed=bool(rc==0 and (scores<=means).all()),
                         failed=[n for n,x,y in zip(names,scores,means) if not x<=y])
    cases.append(aggregate)
    def counts(rows):
        p=sum(r['passed'] for r in rows)
        return {'total':len(rows),'pass':p,'fail':len(rows)-p}
    families={k:counts([r for r in cases if r['family']==k]) for k in sorted({r['family'] for r in cases})}
    out=Path('/logs/verifier')
    result=dict(counts=counts(cases),families=families,cases=cases)
    (directory/'results').write_text(json.dumps(result,indent=2,allow_nan=False))
    (out/'results.json').write_bytes((directory/'results').read_bytes())
    (out/'reward.txt').write_text('1.0\n' if counts(cases)['fail']==0 else '0.0\n')


if __name__=='__main__':
    main(Path(sys.argv[1]))
