import ctypes, hashlib, json, os, resource, shutil, signal, subprocess, tempfile, time
from pathlib import Path
from phantom import generate, names, edges, normal, unit, np

columns=['Target','Excursion','Normal','Strain','Tail']
limits=[.29,.58,.083,.012,.65]
pooled=[.225,.48,.053,.0084,.50]
MiB=1<<20
logs=Path('/logs/verifier')

def measure(raw,data):
    X,s,t,f,K,vol,U,h,area,fid,weights=data
    n=len(X)
    if len(raw)>=MiB+1 or len(raw.split())!=12*n:
        raise ValueError('output length')
    F,V=np.array(raw.split(),float).reshape(2,3*n,2)
    if not np.all(np.isfinite([F,V])) or max(abs(F).max(),abs(V).max())>1e6:
        raise ValueError('invalid field')
    interior=abs(F[3*s:]).max()
    residual=abs(K@V-F).max()
    V=V.T.reshape(2,n,3)
    inv=np.linalg.inv(edges(X,t))
    grads=np.array([inv@edges(v,t) for v in V])
    J=np.eye(3)+grads[0]+np.r_[h,0][:,None,None,None]*grads[1]
    det=np.linalg.det(J)
    sv=np.linalg.svd(J,compute_uv=False)
    stats=dict(interior=interior,residual=residual,det_min=det.min(),det_max=det.max(),
               sv_min=sv.min(),sv_max=sv.max())
    failures=[key for key,val in dict(interior=interior<=1e-9,equilibrium=residual<=1e-5,
              determinant=det.min()>=.64 and det.max()<=1.36,
              stretch=sv.min()>=.58 and sv.max()<=1.42).items() if not val]
    a,b=V-U
    dist,offset,strain=[],[],[]
    for level in (-1,0,1):
        e=a+level*b
        dist.extend(np.linalg.norm(np.einsum('ij,ijk->ik',weights,e[fid]),axis=1))
        N=unit(normal(X+U[0]+level*U[1],f))
        offset.append(np.average(np.sum(e[f].mean(1)*N,1)**2,weights=area))
        G=inv@edges(e,t)
        strain.append(np.average(np.sum(((G+G.transpose(0,2,1))/2)**2,(1,2)),weights=vol))
    vals=[np.mean(dist),2*np.sqrt(np.mean(np.sum(b*b,1))),np.sqrt(np.mean(offset)),
          np.sqrt(np.mean(strain)),np.percentile(dist,95)]
    return vals,stats,failures

def drop():
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)

def cap(key,x):
    resource.setrlimit(key,(x,x))

def build(root):
    src=Path('/workspace')
    root.chmod(0o711)
    work=root/'build'
    work.mkdir()
    (work/'src').mkdir()
    for line in Path('/tests/core.sha256').read_text().splitlines():
        digest,p=line.split()
        content=(src/p).read_bytes()
        if hashlib.sha256(content).hexdigest()!=digest:
            raise ValueError('modified engine')
        (work/p).write_bytes(content)
    for p in ('Model.h','ForceModel.cpp','ForceDrivenRegistration.cpp'):
        path=src/'src'/p
        if path.is_symlink() or not path.is_file() or path.stat().st_size>MiB:
            raise ValueError('source file')
        (work/'src'/p).write_bytes(path.read_bytes())
    os.chown(work,65534,65534)
    def prepare():
        drop()
        cap(resource.RLIMIT_AS,2560*MiB)
        cap(resource.RLIMIT_FSIZE,128*MiB)
    proc=subprocess.Popen(['/usr/bin/make','-j1'],cwd=work,env={'PATH':'/usr/bin:/bin'},
                          start_new_session=True,preexec_fn=prepare,stdout=subprocess.DEVNULL)
    try:
        if proc.wait(timeout=150): raise ValueError('build')
    finally:
        kill(proc)
    jail=root/'jail'
    jail.mkdir()
    shutil.copyfile(work/'register',jail/'register')
    (jail/'register').chmod(0o555)
    return jail

def kill(proc):
    try: os.killpg(proc.pid,signal.SIGKILL)
    except ProcessLookupError: pass

def run(jail,raw):
    lib=ctypes.CDLL('libseccomp.so.2')
    lib.seccomp_init.restype=ctypes.c_void_p
    def isolate():
        os.chroot(jail)
        os.chdir('/')
        drop()
        cap(resource.RLIMIT_AS,2560*MiB)
        cap(resource.RLIMIT_FSIZE,MiB)
        cap(resource.RLIMIT_CORE,0)
        ctx=ctypes.c_void_p(lib.seccomp_init(0x7fff0000))
        for call in (b'socket',b'ptrace',b'process_vm_writev',b'process_vm_readv',b'kill',b'setsid',b'setpgid'):
            if lib.seccomp_rule_add(ctx,0x50001,lib.seccomp_syscall_resolve_name(call),0):
                raise RuntimeError('filter')
        if lib.seccomp_load(ctx): raise RuntimeError('sandbox')
    with tempfile.TemporaryFile() as out:
        p=subprocess.Popen(['/register'],stdin=-1,stdout=out,stderr=-3,env={'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},
                           start_new_session=True,preexec_fn=isolate)
        try:
            p.communicate(raw,timeout=30)
            if p.returncode: raise ValueError('exit '+str(p.returncode))
        finally:
            kill(p)
        out.seek(0)
        return out.read(MiB+1)

def main(tmp):
    cases=[]
    rows=[]
    start=time.monotonic()
    try:
        jail=build(Path(tmp))
        error=None
    except Exception as ex:
        error=str(ex)
    build_sec=time.monotonic()-start
    for k,name in enumerate(names):
        c=dict(name=name+'-'+str(1+k//6),family=name)
        before=time.monotonic()
        try:
            if error: raise ValueError(error)
            raw,data=generate(k)
            vals,c['physics'],fail=measure(run(jail,raw),data)
            rows.append(vals)
            c['metrics']=dict(zip(columns,vals))
            c['failed']=fail+[key for key,v,l in zip(columns,vals,limits) if v>l]
        except Exception as ex:
            c['failed']=[str(ex)]
        c['pass']=not c['failed']
        c['seconds']=time.monotonic()-before
        cases.append(c)
    mean=np.mean(rows,0) if len(rows)==12 else []
    pf=[key for key,v,l in zip(columns,mean,pooled) if v>l] if len(mean) else ['incomplete']
    cases.append({'name':'pooled','family':'pooled','metrics':dict(zip(columns,mean)),'failed':pf,'pass':not pf})
    def counts(group):
        p=sum(c['pass'] for c in group)
        return {'total':len(group),'pass':p,'fail':len(group)-p}
    result=dict(counts=counts(cases),cases=cases,build_sec=build_sec,
                families={n:counts([c for c in cases if c['family']==n]) for n in sorted(set(names+['pooled']))})
    (logs/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    (logs/'reward.txt').write_text('0.0\n' if result['counts']['fail'] else '1.0\n')
