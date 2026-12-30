import hashlib,json,math,os,resource,shutil,signal,stat,subprocess,tempfile,time
from pathlib import Path
log=Path('/logs/verifier')
root=Path.cwd()
work=root/'build'
jail=root/'run'
axes=['tissue','interface','linear','moment','marker','deformation']
limits=[.0173,.00433,.00113,.00123,.0055,.0088]
single=[
    [.0140,.00350,.00070,.00095,.00410,.00740],
    [.0155,.00387,.00148,.00141,.00417,.00655],
    [.0170,.00427,.00117,.00126,.00460,.00685],
    [.0186,.00462,.00115,.00166,.00647,.00930],
    [.0200,.00499,.00218,.00194,.00850,.0150],
    [.0216,.00536,.00140,.00142,.00975,.0155],
]
low=[1]*4+[.1]*2+[1.18]*2+[.025]*2
high=[4]*4+[.72]*2+[1.98]*2+[.36]*2
mid=[(a+b)/2 for a,b in zip(low,high)]
families=['fast-x','oblique-y','crossing-z','slow-x','drift-y','long-z']
cases=[]
start=time.monotonic()
def record(group,name,ok,**details):
    cases.append(dict(family=group,name=name,**{'pass':bool(ok)},**details))
def require(cond,msg):
    if not cond:raise ValueError(msg)
def command(args,data='',build=False):
    def isolate():
        os.setsid()
        if not build:
            os.chroot('.')
            os.chdir('/')
        os.setgroups([])
        os.setgid(65534)
        os.setuid(65534)
        for key,n in [(resource.RLIMIT_CORE,0),(resource.RLIMIT_AS,(3072 if build else 768)<<20),
                      (resource.RLIMIT_FSIZE,(256 if build else 2)<<20),(resource.RLIMIT_NPROC,0)]:
            if build and key==resource.RLIMIT_NPROC:continue
            resource.setrlimit(key,(n,n))
    with tempfile.TemporaryFile() as out,tempfile.TemporaryFile() as err:
        p=subprocess.Popen(args,cwd=work if build else jail,env={'PATH':'/usr/bin:/bin','TMPDIR':'.'},
            stdin=subprocess.PIPE,stdout=out,stderr=err,preexec_fn=isolate)
        try:
            p.communicate(data.encode(),timeout=160 if build else 30)
        finally:
            try:os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            p.wait()
        if p.returncode:
            err.seek(0)
            raise ValueError(f'exit {p.returncode} '+err.read(400).decode(errors='replace'))
        out.seek(0)
        return out.read(2<<20)
def setup():
    work.mkdir()
    jail.mkdir(mode=0o755)
    src=Path('/workspace')
    require(not (src/'core').is_symlink(),'core link')
    files={s.split()[1]:s.split()[0] for s in Path('fixed.sha256').read_text().splitlines()}
    for rel in [*files,'identify.cpp','core/mpm_rigid_contact.h','core/constitutive_models.h']:
        path=src/rel
        st=path.lstat()
        require(stat.S_ISREG(st.st_mode) and st.st_size<=262144,rel)
        data=path.read_bytes()
        if rel in files:require(hashlib.sha256(data).hexdigest()==files[rel],rel)
        dest=work/rel
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(data)
    shutil.copyfile('observer.cpp',work/'observer.cpp')
    os.chown(work,65534,65534)
    command(['/bin/sh','build.sh'],build=True)
    shutil.copyfile(work/'bench',jail/'bench')
    (jail/'bench').chmod(0o555)
def run(data,n,fit=False):
    v=list(map(float,command(['/bench']+(['fit'] if fit else []),data).split()))
    require(len(v)==n and all(map(math.isfinite,v)),'shape or nonfinite')
    if not fit:require(.65<=v[0]<=1<=v[1]<=1.45,'determinant')
    return v
def scores(d,p,f,bank,x):
    y=d['truth']
    n=int(d['replay'].split()[2])
    def features(v,phase,states):
        prev=[0.]*12
        out=[[],[],[],[]]
        for k in range(n):
            a=phase[k%len(phase)]
            j=2+84*k
            for c in range(12):
                rho=(.12,.47)[int(states[k%len(states)])]
                z=(1-rho)*v[j+c]+rho*prev[c]
                out[c//3%2].append(v[j+c])
                out[c//3%2].append((1-a)*z+a*prev[c])
                prev[c]=z
            out[2].extend(v[j+12:j+84])
        for j in range(2+87*n,len(v),12):
            out[3].extend(v[j+3+c]-(c%4==0) for c in range(9))
        return out
    e=[((u-v)/(b-a))**2 for u,v,a,b in zip(p,d['target'],low,high)]
    result=[math.sqrt(sum(e[:6])/6),math.sqrt(sum(e[6:])/4)]
    for u,v in zip(features(x,f,bank),features(y,d['phase'],d['bank'])):
        result.append(math.sqrt(sum((a-b)**2 for a,b in zip(u,v))/sum(b*b for b in v)))
    require(all(map(math.isfinite,result)),'overflow')
    return result
def evaluate():
    setup()
    record('build','fresh',True)
    pooled=[]
    for i in range(12):
        d=json.loads(Path(f'{i}.json').read_text())
        group=families[i%6]
        require(int(d['replay'].split()[2])==[36,44,53,62,71,80][i%6],'regime')
        def replay(p):
            return run(d['replay']+' '.join(map(str,p))+'\n',len(d['truth']))
        try:
            x=replay(mid)
            ratio=max(abs(a-b)/(.0003+.00002*abs(b)) for a,b in zip(x,d['mid']))
            record(group,f'mid-{i}',ratio<=1,ratio=ratio)
        except Exception as exc:
            record(group,f'mid-{i}',False,error=str(exc))
        try:
            v=run(d['fit'],10+2*len(d['phase']),True)
            k=10+len(d['phase'])
            p,f,bank=v[:10],v[10:k],v[k:]
            require(all(u in (0,1) for u in bank),'bank')
            require(all(a<=u<=b for u,a,b in zip(p,low,high)) and all(.02<=u<=.48 for u in f),'bounds')
            values=scores(d,p,f,bank,replay(p))
            pooled.append(values)
            for key,value,bound in zip(axes,values,single[i%6]):
                record(group,f'{key}-{i}',value<=bound,value=value,limit=bound)
        except Exception as exc:
            for key in axes:record(group,f'{key}-{i}',False,error=str(exc))
    for j,key in enumerate(axes):
        value=sum(v[j] for v in pooled)/12 if len(pooled)==12 else None
        record('pooled',key,value is not None and value<=limits[j],value=value,limit=limits[j])
def counts(rows):
    n=sum(c['pass'] for c in rows)
    return {'total':len(rows),'pass':n,'fail':len(rows)-n}
if __name__=='__main__':
    try:evaluate()
    except Exception as e:record('infra','verification',False,error=str(e))
    stats=counts(cases)
    report=dict(counts=stats,cases=cases,elapsed=time.monotonic()-start,
        families={g:counts([c for c in cases if c['family']==g]) for g in families+['build','pooled','infra']})
    (log/'results.json').write_text(json.dumps(report,allow_nan=False,indent=2))
    if stats['pass']==stats['total']==91:(log/'reward.txt').write_text('1.0\n')
