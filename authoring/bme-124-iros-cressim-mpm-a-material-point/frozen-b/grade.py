import os, sys, math, stat, hashlib, json, time, resource, subprocess, signal
from pathlib import Path

root=Path(sys.argv[1])
logs=Path('/logs/verifier')
src=root/'src'
start=time.monotonic()
regimes=['balanced','slow_relaxation','rapid_relaxation','shared_load','light_needle','light_thread']
axes=['tissue','interface','linear','moment','marker','deformation']
pool=[.01405,.00205,.000955,.00121,.00271,.00720]
single=[.0256,.00575,.00270,.00378,.00685,.01375]
lo=[1]*4+[.10]*2+[1.18]*2+[.025]*2
hi=[4]*4+[.72]*2+[1.98]*2+[.36]*2
mid=[(a+b)/2 for a,b in zip(lo,hi)]
env={'PATH':'/usr/bin:/bin','LC_ALL':'C','TMPDIR':str(src)}
MiB=1<<20

def check(condition,msg):
    if not condition:
        raise ValueError(msg)

def limit(kind,n):
    resource.setrlimit(kind,(n,n))

def isolate():
    os.chroot(root/'jail')
    os.chdir('/')
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)
    limit(resource.RLIMIT_AS,768*MiB)
    limit(resource.RLIMIT_FSIZE,2*MiB)
    limit(resource.RLIMIT_CORE,0)
    limit(resource.RLIMIT_NPROC,0)

def compile_code():
    (src/'core').mkdir(parents=True)
    fixed=dict(reversed(l.split()) for l in Path('fixed.sha256').read_text().splitlines())
    for name in [*fixed,'core/constitutive_models.h','core/mpm_rigid_contact.h','identify.cpp']:
        f=Path('/workspace')/name
        st=f.lstat()
        check(stat.S_ISREG(st.st_mode) and st.st_size<=256*1024,'source '+name)
        data=f.read_bytes()
        if name in fixed:
            check(hashlib.sha256(data).hexdigest()==fixed[name],'digest '+name)
        (src/name).write_bytes(data)
    (src/'observer.cpp').write_bytes(Path('observer.cpp').read_bytes())
    root.chmod(0o711)
    src.chmod(0o755)
    os.chown(src,65534,65534)
    # Prevent the compiler from including hidden data via absolute paths.
    for fixture in Path('.').glob('*.json'):
        fixture.chmod(0o600)
    with open(root/'compiler','wb') as err:
        result=subprocess.run(['/bin/sh','build.sh'],cwd=src,env=env,user=65534,group=65534,
            extra_groups=[],timeout=160,stdout=err,stderr=err,
            preexec_fn=lambda:limit(resource.RLIMIT_AS,2800*MiB))
    check(result.returncode==0,'build failed')
    jail=root/'jail'
    jail.mkdir()
    (src/'bench').rename(jail/'bench')
    (jail/'bench').chmod(0o555)

def invoke(data,count,fit=False):
    with open(root/'stdout','w+b') as out,open(root/'stderr','w+b') as err:
        p=subprocess.Popen(['/bench']+['fit']*fit,stdin=subprocess.PIPE,stdout=out,stderr=err,
                           env={},preexec_fn=isolate,start_new_session=True)
        try:
            p.communicate(data.encode(),timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL)
            p.wait()
            raise ValueError('timeout')
        check(p.returncode==0,'exit '+str(p.returncode))
        check(max(out.tell(),err.tell())<=2*MiB,'stream size')
        out.seek(0)
        raw=out.read().split()
        check(len(raw)==count,'output shape')
        vals=list(map(float,raw))
        check(all(map(math.isfinite,vals)),'nonfinite')
        return vals

def replay(f,p):
    values=invoke(f['replay']+' '.join(map(str,p))+'\n',len(f['target']))
    check(.65<=values[0]<=1<=values[1]<=1.45,'determinant')
    return values

def scores(f,p,x):
    e=[(a-b)/(h-l) for a,b,h,l in zip(p,f['p'],hi,lo)]
    def rms(y):return math.sqrt(math.fsum(a*a for a in y)/len(y))
    d=f['d']
    end=2+d*f['k']
    diff=[0.]*4
    norm=[0.]*4
    for i in range(2,len(x)):
        if i<end:
            c=(i-2)%d
            g=c//3%2 if c<12 else 2
            identity=0
        else:
            c=(i-end)%12
            if c<3:continue
            identity=int(c in (3,7,11))
            g=3
        y=f['target'][i]
        diff[g]+=(x[i]-y)**2
        norm[g]+=(y-identity)**2
    return [rms(e[:6]),rms(e[6:])]+[math.sqrt(a/b) for a,b in zip(diff,norm)]

def evaluate():
    cases=[]
    error=None
    try:compile_code()
    except Exception as exc:error=str(exc)
    for i in range(12):
        case={'id':i,'family':regimes[i//2],'pass':False}
        cases.append(case)
        phase='build'
        try:
            if error:raise ValueError(error)
            f=json.loads(Path(str(i)+'.json').read_text())
            phase='nominal'
            x=replay(f,mid)
            ratio=max(abs(a-b)/(.0003+.00002*abs(b)) for a,b in zip(x,f['nominal']))
            case['nominal_ratio']=ratio
            check(ratio<=1,'trace mismatch')
            phase='fit'
            p=invoke(f['fit'],10,True)
            check(all(a<=v<=b for a,v,b in zip(lo,p,hi)),'parameter bounds')
            phase='transfer'
            y=replay(f,p)
            case['J']=y[:2]
            s=scores(f,p,y)
            case['scores']=dict(zip(axes,s))
            case['failed']=[a for a,v,b in zip(axes,s,single) if v>b]
            case['pass']=not case['failed']
        except Exception as exc:case['error']=phase+' '+str(exc)[:120]
    pooled={'id':12,'family':'pooled','pass':False}
    if all('scores' in c for c in cases):
        means=[math.fsum(c['scores'][a] for c in cases)/12 for a in axes]
        pooled['scores']=dict(zip(axes,means))
        pooled['failed']=[a for a,v,b in zip(axes,means,pool) if v>b]
        pooled['pass']=not pooled['failed']
    cases.append(pooled)
    def counts(rows):
        n=sum(c['pass'] for c in rows)
        return {'total':len(rows),'pass':n,'fail':len(rows)-n}
    families={g:counts([c for c in cases if c['family']==g]) for g in regimes+['pooled']}
    result=dict(counts=counts(cases),families=families,cases=cases,seconds=time.monotonic()-start)
    (logs/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    if not result['counts']['fail']:(logs/'reward.txt').write_text('1.0\n')
evaluate()
