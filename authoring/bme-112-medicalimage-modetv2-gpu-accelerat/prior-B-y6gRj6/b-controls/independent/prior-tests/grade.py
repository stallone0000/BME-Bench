import sys, subprocess, hashlib, json, traceback
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
sys.path.append('/tests')
from phantoms import plans,generate

names=['tissue','interface','volume','roundtrip','bending']
limits=np.array([[.135,.208,.0125,.00134,.00375],
                 [.198,.268,.0265,.00172,.00470]])
def jac(u):
    g=np.stack(np.gradient(u,axis=(2,3,4)),axis=2)
    return np.linalg.det(g.transpose(0,3,4,5,1,2)+np.eye(3))

def measure(u,t,labels,pitch):
    s=np.array(pitch)[None,:,None,None,None]
    dims=labels.shape[1:]
    p=np.indices(dims)[None]
    mask=(labels>0)&((p+t>=1)&(p+t<=np.array(dims)[None,:,None,None,None]-2)).all(1)
    edge=np.zeros_like(mask)
    bend=[]
    rev=np.empty_like(u)
    for j in range(3):
        r=np.moveaxis(labels,j+1,0)
        e=np.moveaxis(edge,j+1,0)
        cross=(r[1:]!=r[:-1])&(r[1:]>0)&(r[:-1]>0)
        e[1:]|=cross
        e[:-1]|=cross
        bend.append(np.mean((s*np.diff(u,n=2,axis=j+2)/pitch[j]**2)**2))
        for d in range(2):
            rev[d,j]=map_coordinates(u[1-d,j],p[0]+u[d],order=1,mode='nearest')
    a,b=jac(u),jac(t)
    assert b.min()>0 and (edge&mask).any()
    err=np.sum(((u-t)*s)**2,axis=1)
    vals=[np.sqrt(err[mask].mean()),np.quantile(np.sqrt(err[edge&mask]),.95),
          np.abs(np.log(a[mask].clip(1e-12))-np.log(b[mask].clip(1e-12))).mean(),
          np.sqrt(np.sum(((u+rev)*s)**2,axis=1)[mask].mean()),np.sqrt(np.mean(bend))]
    assert np.isfinite(vals).all()
    return np.array(vals),float(a.min())

cases=[]
def record(group,name,ok,**data):
    cases.append(dict(family=group,name=name,passed=bool(ok),**data))

def grade():
    for line in Path('/tests/immutable.sha256').read_text().splitlines():
        digest,file=line.split()
        path=Path('/workspace')/file
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError('changed '+file)
    refs=[]
    for i in range(len(plans)):
        pair,t,l=generate(i)
        assert np.isfinite(pair).all()
        np.save(f'{i}.npy',pair)
        refs.append((t,l))
    subprocess.run([sys.executable,'-I','-B','-X','pycache_prefix=./empty','/tests/infer.py',
                    json.dumps([p[2] for p in plans])],timeout=510,check=True)
    record('integration','audited_decoder',True)
    rss,gpu=json.loads(Path('peak.json').read_text())
    assert all(type(x)==int and x>0 for x in (rss,gpu))
    record('memory','peak',gpu<=2**31 and gpu+rss<=3*2**30,rss=rss,gpu=gpu)
    scores=[]
    for i,(group,shape,pitch,*_) in enumerate(plans):
        path=Path(f'out{i}.npy')
        assert path.is_file() and not path.is_symlink() and path.stat().st_size<5_000_000
        u=np.load(path,allow_pickle=False)
        assert u.shape==(2,3,*shape) and u.dtype==np.float32 and np.isfinite(u).all()
        vals,minimum=measure(u.astype(float),*refs[i],pitch)
        scores.append(vals)
        record(group,f'pair_{i:02}',minimum>0 and (vals<=limits[1]).all(),
               min_j=minimum,metrics=dict(zip(names,vals)),failed=[n for n,x,y in zip(names,vals,limits[1]) if x>y]+(['fold'] if minimum<=0 else []))
    for n,x,y in zip(names,np.mean(scores,axis=0),limits[0]):
        record('mean',n,x<=y,value=x,limit=y)

try:
    grade()
except Exception as exc:
    traceback.print_exc()
    record('execution','failure',False,error=str(exc)[:512])
families={}
for c in cases:
    f=families.setdefault(c['family'],dict(total=0,fail=0))
    f['total']+=1
    f['fail']+=int(not c['passed'])
for f in families.values():
    f['pass']=f['total']-f['fail']
passed=sum(c['passed'] for c in cases)
logs=Path('/logs/verifier')
(logs/'results.json').write_text(json.dumps(dict(counts={'total':len(cases),'pass':passed,'fail':len(cases)-passed},families=families,cases=cases),indent=2,allow_nan=False))
(logs/'reward.txt').write_text('1.0\n' if passed==len(cases)==23 else '0.0\n')
