import sys, os, subprocess as sp, resource, ctypes, signal, hashlib, stat, json
from pathlib import Path
sys.path.insert(0,'/tests')
from liver import generate, REGIMES, edges, surface, np

ROOT=Path(sys.argv[1])
LOG=Path('/logs/verifier')
# Pooled first, then increasing mean acquisition noise.
LIMITS=np.array([
    [.29, .72, .108, .0125, .68],
    [.18, .49, .064, .0081, .42],
    [.52, .93, .150, .0170, 1.35],
    [.52, 1.54, .180, .0200, 1.35],
])
NAMES=['target','excursion','normal','strain','tail']
MB=1024**2
lib=ctypes.CDLL('libseccomp.so.2')
lib.seccomp_init.restype=ctypes.c_void_p

def isolate(run):
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    size=(2560 if run else 3072)*MB
    resource.setrlimit(resource.RLIMIT_AS,(size,size))
    if run:
        os.chroot('.')
        os.chdir('/')
        resource.setrlimit(resource.RLIMIT_FSIZE,(MB,MB))
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)
    ctx=ctypes.c_void_p(lib.seccomp_init(0x7fff0000))
    blocked='socket ptrace process_vm_writev process_vm_readv setsid setpgid'
    if run: blocked+=' clone clone3 fork vfork'
    for call in blocked.split():
        num=lib.seccomp_syscall_resolve_name(call.encode())
        if num>=0 and lib.seccomp_rule_add(ctx,0x50001,num,0): os._exit(125)
    if lib.seccomp_load(ctx): os._exit(125)

def execute(cmd,cwd,timeout,data=None):
    run=data is not None
    with open(ROOT/'stream','w+b') as out:
        p=sp.Popen(cmd,cwd=cwd,stdin=sp.PIPE,stdout=out if run else sp.DEVNULL,
                   stderr=sp.DEVNULL if run else None,start_new_session=True,
                   env=dict(PATH='/usr/bin:/bin',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
                   preexec_fn=lambda:isolate(run))
        try:
            p.communicate(data,timeout=timeout)
        finally:
            try: os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            p.wait()
        if p.returncode: raise ValueError(f'{cmd[0]} exit {p.returncode}')
        out.seek(0)
        return out.read(MB+1)

def build():
    src=Path('/workspace/src')
    if not stat.S_ISDIR(src.lstat().st_mode): raise ValueError('src')
    work=ROOT/'build'
    (work/'src').mkdir(parents=True)
    for line in Path('core.sha256').read_text().splitlines():
        digest,name=line.split()
        file=Path('/workspace')/name
        if not stat.S_ISREG(file.lstat().st_mode) or file.stat().st_size>MB:
            raise ValueError(name)
        b=file.read_bytes()
        if hashlib.sha256(b).hexdigest()!=digest: raise ValueError('changed '+name)
        (work/name).write_bytes(b)
    for name in ['ForceModel.cpp','ForceDrivenRegistration.cpp','Model.h']:
        file=src/name
        st=file.lstat()
        if not stat.S_ISREG(st.st_mode) or st.st_size>MB: raise ValueError(name)
        (work/'src'/name).write_bytes(file.read_bytes())
    ROOT.chmod(0o711)
    work.chmod(0o777)
    execute(['make','-j1'],work,150)
    jail=ROOT/'empty'
    jail.mkdir()
    binary=work/'register'
    if not stat.S_ISREG(binary.lstat().st_mode): raise ValueError('missing executable')
    (jail/'register').write_bytes(binary.read_bytes())
    (jail/'register').chmod(0o555)
    return jail

def score(raw,case):
    X,m,t,f,K,v,inv,area,U,h,sig,fid,w=case
    n=len(X)
    if len(raw)>MB: raise ValueError('output limit')
    fields=np.array(raw.split(),dtype=float).reshape(2,3*n,2)
    if not np.isfinite(fields).all() or np.abs(fields).max()>1e6:
        raise ValueError('invalid fields')
    F,D=fields
    interior=np.abs(F[3*m:]).max()
    equilibrium=np.abs(K@D-F).max()
    pred=D.T.reshape(2,n,3)
    gradients=np.vstack([inv@edges(X+pred[0]+p*pred[1],t) for p in [*h,0]])
    d=np.linalg.det(gradients)
    b=np.linalg.svd(gradients,compute_uv=False)
    bounds=[interior,equilibrium,d.min(),d.max(),b.min(),b.max()]
    safe=interior<=1e-9 and equilibrium<=1e-5 and d.min()>=.64 and d.max()<=1.36 and b.min()>=.58 and b.max()<=1.42
    offset,delta=pred-U
    errors,normal,strain=[],[],[]
    for p in (-1,0,1):
        e=offset+p*delta
        errors.extend(np.linalg.norm((w[:,:,None]*e[fid]).sum(1),axis=1))
        normals=surface(X+U[0]+p*U[1],f)[0]
        normal.append(np.average((normals*e[f].mean(1)).sum(1)**2,weights=area))
        G=inv@edges(e,t)
        strain.append(np.average((((G+G.transpose(0,2,1))/2)**2).sum((1,2)),weights=v))
    values=np.array([np.mean(errors),2*np.sqrt(np.mean((delta**2).sum(1))),
                     np.sqrt(np.mean(normal)),np.sqrt(np.mean(strain)),np.percentile(errors,95)])
    return values,bool(safe),bounds

def record(label,values,level,safe=True):
    failed=[name for name,a,b in zip(NAMES,values,LIMITS[level]) if a>b]
    if not safe: failed.append('physics')
    return dict(family=label,passed=not failed,failed=failed,metrics=dict(zip(NAMES,values.tolist())),
                limits=LIMITS[level].tolist())

def main():
    rows=[]
    metrics=[]
    try: jail=build()
    except Exception as exc: jail=None; reason=str(exc)
    for i,(name,*_) in enumerate(REGIMES):
        try:
            if jail is None: raise ValueError(reason)
            data,case=generate(i)
            values,safe,bounds=score(execute(['/register'],jail,30,data),case)
            s=case[10].mean()
            row=record(name,values,1 if s<.5 else 2 if s<.8 else 3,safe)
            row.update(sigma=s,physics=dict(zip(['interior','residual','det_min','det_max','sv_min','sv_max'],map(float,bounds))))
            metrics.append(values)
        except Exception as exc:
            row=dict(family=name,passed=False,error=str(exc)[:180])
        rows.append(dict(id=i,**row))
    pooled=record('pooled',np.mean(metrics,axis=0),0) if len(metrics)==12 else dict(passed=False,error='incomplete')
    def counts(group):
        passed=sum(x['passed'] for x in group)
        return dict(total=len(group),**{'pass':passed,'fail':len(group)-passed})
    families={k:counts([x for x in rows if x['family']==k]) for k,*_ in REGIMES}
    result=dict(counts=counts(rows),families=families,cases=rows,pooled=pooled)
    (LOG/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    if pooled['passed'] and not result['counts']['fail']:
        (LOG/'reward.txt').write_text('1.0\n')

if __name__=='__main__': main()
