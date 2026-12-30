import hashlib,json,os,resource,shutil,signal,subprocess,sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,'/tests')
from ensemble import families,generate

limits=np.array([
[759,541,17468,574,14036],[957,2049,21503,1009,20951],
[357,970,9065,227,13953],[473,1058,13263,138,9677],
[979,2028,25625,1050,51694],[499,1045,12637,385,14109]])/1e6
tmp=Path(sys.argv[1])
src=Path('/workspace')
def check(ok,why):
    if not ok: raise ValueError(why)

def restrict():
    os.setsid()
    resource.setrlimit(resource.RLIMIT_AS,(2**31,)*2)
    resource.setrlimit(resource.RLIMIT_FSIZE,(2**25,)*2)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)

def execute(args,seconds,input_file,output_file):
    with open(input_file,'rb') as inp, open(output_file,'wb') as out:
        p=subprocess.Popen(args,stdin=inp,stdout=out,stderr=subprocess.STDOUT,
                           cwd=tmp,preexec_fn=restrict,env={'PATH':'/usr/bin:/bin','TMPDIR':str(tmp/'build')})
        try:
            check(p.wait(seconds)==0,'exit '+str(p.returncode))
        finally:
            try: os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            p.wait()

def compile_once():
    tmp.chmod(0o755)
    (tmp/'build').mkdir()
    os.chown(tmp/'build',65534,65534)
    (tmp/'core').mkdir()
    files=['driver.cpp','core/pop_model.cpp','core/generic_tree_prober.cpp',
           'core/ancestral_tree_prober.cpp','core/coalescent.cpp','core/panel.cpp']
    for item in src.rglob('*'):
        name=str(item.relative_to(src))
        if item.is_file() and (name in files or item.suffix in {'.h','.hpp','.hh','.hxx','.inc','.ipp','.tpp',''}):
            check(not item.is_symlink(),'symbolic link')
            if name.startswith('build/') or name=='panel': continue
            (tmp/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(item,tmp/name)
    for line in Path('/tests/immutable').read_text().splitlines():
        digest,name=line.split()
        check(hashlib.sha256((tmp/name).read_bytes()).hexdigest()==digest,'modified '+name)
    execute(['g++','-std=c++20','-O3','-ffp-contract=off','/tests/guard.cpp',*files,
             '-o','build/run'],100,'/dev/null',tmp/'compile.log')

def penalties(r,p,ids,weights,F):
    w=np.exp(r-r.max())
    w/=w.sum()
    D,B,T=p.shape
    e=np.stack([p[:,:,h*T//3:(h+1)*T//3].mean(2) for h in range(3)],2)
    u=e-np.einsum('i,ibh->bh',w,e)
    axes=[e[:,::2]+e[:,1::2],p[:,1::2].sum(1),u*u,e[:,:,2]-e[:,:,0],
          u[:,:,0,None]*u[:,None,:,2]]
    result=[]
    for axis in axes:
        X=axis.reshape(D,-1)
        mu=w@X
        v=max(1e-15,w@np.sum((X-mu)**2,axis=1))
        result.append(sum(k*np.sum((weights[k]@X[ids[:k]]-mu)**2)/v for k in weights)/3)
    return np.array(result)

def evaluate(i,record):
    r,p,F=generate(i,tmp/'data')
    D,B,T=p.shape
    start=time.monotonic()
    execute(['build/run'],30,tmp/'data',tmp/'out')
    record['seconds']=time.monotonic()-start
    def row(stream,n,cast=float):
        tokens=stream.readline(2**20).split()
        check(len(tokens)==n,'column count')
        values=np.array([cast(a) for a in tokens])
        check(np.isfinite(values).all(),'nonfinite')
        return values
    with open(tmp/'out','rb') as f:
        data=np.stack([row(f,1+B*T) for _ in range(D)])
        ids=row(f,4*F,int)
        check(min(ids)>=0 and max(ids)<D and len(set(ids))==4*F,'indices')
        weights={}
        v=row(f,7*F)
        for k in [F,2*F,4*F]:
            a=v[k-F:2*k-F]
            check(abs(sum(a)-1)<=1e-10 and min(a)>=.1/k-1e-12 and max(a)<=3/k+1e-12,'weights')
            weights[k]=a
        check(not f.read(1),'extra output')
    q=data[:,1:].reshape(p.shape)
    errors=[abs(data[:,0]-r).max(),abs(p-q).max(),abs(q.sum(1)-1).max()]
    record['errors']=errors
    check(min(q.flat)>=-1e-12 and max(q.flat)<=1+1e-12 and
          all(a<=b for a,b in zip(errors,[2e-8,2e-9,1e-10])),'biology')
    score=penalties(r,p,ids,weights,F)
    ceiling=limits[4 if D>=224 else (F-6)//2]
    record.update(scores=score.tolist(),limits=ceiling.tolist())
    record['pass']=bool(np.all(score<=ceiling))

cases=[]
try:
    compile_once()
    failure=None
except Exception as exc:
    failure=str(exc)
    if (tmp/'compile.log').exists(): print((tmp/'compile.log').read_bytes()[:2000])
for i in range(12):
    record={'family':families[i%6],'index':i,'pass':False}
    cases.append(record)
    try:
        check(not failure,failure)
        evaluate(i,record)
    except Exception as exc: record['error']=str(exc)[:300]
    print(record,flush=True)
pool={'family':'pooled','pass':False,'limits':limits[-1].tolist()}
if all('scores' in c for c in cases):
    mean=np.mean([c['scores'] for c in cases],0)
    pool.update(scores=mean.tolist())
    pool['pass']=bool(np.all(mean<=limits[-1]))
cases.append(pool)
summary={}
for name in families+['pooled']:
    group=[c for c in cases if c['family']==name]
    summary[name]={'pass':sum(c['pass'] for c in group),'total':len(group),'weight':len(group)/13}
passed=sum(c['pass'] for c in cases)
Path('results.json').write_text(json.dumps({'counts':{'total':13,'pass':passed,'fail':13-passed},
    'families':summary,'cases':cases},allow_nan=False,indent=2))
if passed==13: Path('reward.txt').write_text('1.0\n')
