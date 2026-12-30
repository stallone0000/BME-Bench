from pathlib import Path
import sys, resource, subprocess, hashlib, shutil, json, time
import numpy as np
sys.path.insert(0,'/tests')
from histories import generate, names, sizes

limits = np.array([[0.022, 0.0127, 0.1028, 0.0264, 0.2618],
                   [0.031, 0.0122, 0.1304, 0.0237, 0.3185],
                   [0.034, 0.012, 0.1401, 0.0306, 0.3227],
                   [0.0224, 0.0096, 0.1048, 0.021, 0.24]])
logs = Path('/logs/verifier')
workspace = Path('/workspace')
cases = []
scores = []
start = time.monotonic()

def restrict():
    for kind,n in [(resource.RLIMIT_AS,2<<30),(resource.RLIMIT_FSIZE,32<<20),
                   (resource.RLIMIT_CORE,0)]:
        resource.setrlimit(kind,(n,n))

def build():
    fixed = {}
    for line in Path('/tests/fixed').read_text().splitlines():
        digest,path = line.split()
        fixed[path] = digest
    sources = ['driver.cpp']+['core/'+x+'.cpp' for x in
        ('pop_model','generic_tree_prober','ancestral_tree_prober','coalescent','panel')]
    for src in workspace.rglob('*'):
        path = str(src.relative_to(workspace))
        if src.is_file() and (path in sources or path in fixed or src.suffix in ('.h','.hpp','.hh','.inc') or src.suffix not in
                              ('.gch','.o','.so','.a','.pch') and not src.stat().st_mode & 0o111):
            Path(path).parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(src,path)
    for path,digest in fixed.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:
            raise ValueError('modified '+path)
    subprocess.run(['g++','-std=c++20','-O3','-ffp-contract=off',*sources,
                    '/tests/guard.cpp','-o','candidate'],timeout=100,check=True,
                   stderr=subprocess.DEVNULL,preexec_fn=restrict)

def quality(r,p,idx,F):
    w = np.exp(r-r.max())
    w /= w.sum()
    D,B,T = p.shape
    E = np.stack([p[:,:,h*T//3:(h+1)*T//3].mean(axis=2) for h in range(3)],axis=2)
    centered = E-np.einsum("d,dbh->bh",w,E)
    features = [E[:,::2]+E[:,1::2],p[:,1::2].sum(axis=1),
                centered**2,E[:,:,2]-E[:,:,0],
                centered[:,:,0,None]*centered[:,None,:,2]]
    result = []
    for x in features:
        x = x.reshape(D,-1)
        delta = x-w@x
        v = max(1e-15,w@(delta**2).sum(axis=1))
        result.append(np.mean([k*np.sum(delta[idx[:k]].mean(axis=0)**2)/v for k in (F,2*F,4*F)]))
    return np.array(result)

def evaluate(i,c):
    D,N,G,T,M,F = sizes[i]
    with open('input','w') as f:
        r,p = generate(i,f)
    with open('input') as f, open('output','w') as out:
        subprocess.run(['./candidate'],stdin=f,stdout=out,stderr=subprocess.DEVNULL,
                       preexec_fn=restrict,timeout=30,check=True)
    with open('output','rb') as f:
        data = np.empty((D,1+p.shape[1]*T))
        for row in data:
            fields = f.readline(65536).split()
            if len(fields)!=len(row):
                raise ValueError('draw width')
            row[:] = list(map(float,fields))
        panel = list(map(int,f.readline(65536).split()))
        if len(panel)!=4*F or len(set(panel))!=4*F or min(panel)<0 or max(panel)>=D or f.read():
            raise ValueError('panel or extra output')
    if not np.isfinite(data).all():
        raise ValueError('nonfinite')
    q = data[:,1:].reshape(p.shape)
    err = [abs(data[:,0]-r).max(),abs(q-p).max(),abs(q.sum(axis=1)-1).max(),
           max(0,-q.min(),q.max()-1)]
    score = quality(r,p,panel,F)
    scores.append(score)
    c.update(errors=err,penalties=score.tolist(),limits=limits[G-5].tolist())
    return bool(np.all(score<=limits[G-5]) and np.all(np.array(err)<=[2e-8,2e-9,1e-10,1e-12]))

def record(name,fn):
    t = time.monotonic()
    c = dict(name=name)
    try:
        c['pass'] = fn(c)
    except Exception as e:
        c.update(error=str(e)[:250])
        c['pass'] = False
    c['seconds'] = round(time.monotonic()-t,3)
    cases.append(c)
    print(c,flush=True)
    return c['pass']

def pooled(c):
    if len(scores)!=12:
        return False
    avg = np.mean(scores,axis=0)
    c.update(penalties=avg.tolist(),limits=limits[-1].tolist())
    return bool(np.all(avg<=limits[-1]))

built = record('integration',lambda c: build() is None)
for i,name in enumerate(names):
    record(name,lambda c: built and evaluate(i,c))
record('pooled',pooled)
passed = sum(x['pass'] for x in cases)
result = dict(counts={'total':len(cases),'pass':passed,'fail':len(cases)-passed},
              families={x['name']:x['pass'] for x in cases},cases=cases,
              seconds=time.monotonic()-start)
(logs/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2))
if passed==len(cases):
    (logs/'reward.txt').write_text('1.0\n')
