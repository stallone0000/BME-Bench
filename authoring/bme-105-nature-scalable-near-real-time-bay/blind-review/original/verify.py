import sys, subprocess, hashlib, os, signal, resource, json, time
from pathlib import Path
sys.path.insert(0,'/tests')
from workloads import CASES, generate
from reference import np, evaluate, score, LIMITS

tmp=Path(sys.argv[1])
logs=Path('/logs/verifier')
exe=tmp/'run'

def limits():
    for key,n in [(resource.RLIMIT_CORE,0),(resource.RLIMIT_AS,2<<30),(resource.RLIMIT_FSIZE,32<<20)]:
        resource.setrlimit(key,(n,n))

def run(args,seconds,src=None):
    with (tmp/'out').open('wb') as out:
        p=subprocess.Popen(args,stdin=src or subprocess.DEVNULL,stdout=out,
            stderr=subprocess.DEVNULL,preexec_fn=limits,start_new_session=True)
        try:
            if p.wait(timeout=seconds): raise ValueError(f'exit {p.returncode}')
        finally:
            try: os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError: pass

def compile_once():
    for line in Path('/tests/immutable').read_text().splitlines():
        digest,name=line.split()
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:
            raise ValueError('modified '+name)
    run(['g++','-std=c++20','-O3','-ffp-contract=off','driver.cpp',
         'core/pop_model.cpp','core/generic_tree_prober.cpp','core/ancestral_tree_prober.cpp',
         'core/coalescent.cpp','core/panel.cpp','/tests/guard.cpp','-l:libseccomp.so.2','-o',exe],100)

def check(q,row):
    name,D,N,G,T,M,F=CASES[q]
    B=2*G+2
    with (tmp/'case').open('w+') as f:
        draws=list(generate(q,f))
        f.seek(0)
        start=time.monotonic()
        run([exe],30,f)
        row['seconds']=time.monotonic()-start
    rows=(tmp/'out').read_bytes().splitlines()
    if len(rows)!=D+2: raise ValueError('row count')
    mass=np.array(rows.pop().split(),float)
    if mass.shape!=(7*F,) or not np.isfinite(mass).all(): raise ValueError('weight shape or finite')
    for k in (F,2*F,4*F):
        w=mass[k-F:2*k-F]
        if abs(w.sum()-1)>1e-10 or min(w)<.1/k-1e-12 or max(w)>3/k+1e-12:
            raise ValueError('invalid display weights')
    ids=list(map(int,rows.pop().split()))
    if len(ids)!=4*F or len(set(ids))!=4*F or min(ids)<0 or max(ids)>=D:
        raise ValueError('invalid panel')
    A=np.array([r.split() for r in rows],float)
    if A.shape!=(D,B*T+1) or not np.isfinite(A).all(): raise ValueError('shape or finite')
    ref,P=map(np.array,zip(*(evaluate(*d) for d in draws)))
    Y=A[:,1:].reshape(P.shape)
    errors=[abs(A[:,0]-ref).max(),abs(Y-P).max(),abs(Y.sum(1)-1).max(),
            max(0.,-Y.min(),Y.max()-1)]
    values=score(ref,P,ids,mass)
    bound=LIMITS[4 if D>=224 else (F-6)//2]
    row.update(errors=errors,axes=values.tolist(),limits=bound.tolist())
    row['pass']=bool(all(e<=b for e,b in zip(errors,[2e-8,2e-9,1e-10,1e-12])) and np.all(values<=bound))

cases=[]
try:
    compile_once()
    error=None
except Exception as e: error=str(e)
for q,(name,*_) in enumerate(CASES):
    row={'family':name,'pass':False}
    cases.append(row)
    if error: row['error']=error
    else:
        try: check(q,row)
        except Exception as e: row['error']=str(e)[:180]
    print(row,flush=True)
pooled=None
if all('axes' in r for r in cases):
    pooled=np.mean([r['axes'] for r in cases],0).tolist()
cases.append(dict(family="pooled",axes=pooled,limits=LIMITS[-1].tolist(),**{"pass":bool(pooled is not None and np.all(np.array(pooled)<=LIMITS[-1]))}))
passed=sum(r['pass'] for r in cases)
def counts(n,p): return {'total':n,'pass':p,'fail':n-p}
result=dict(counts=counts(len(cases),passed),cases=cases,pooled=pooled,
            families={r['family']:counts(1,int(r['pass'])) for r in cases})
(logs/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
(logs/'reward.txt').write_text('1.0\n' if passed==len(cases) else '0.0\n')
