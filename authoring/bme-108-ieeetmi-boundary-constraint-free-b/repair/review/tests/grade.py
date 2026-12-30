from pathlib import Path
import os, subprocess as sp, resource, signal, time, json, hashlib, stat, ctypes
import numpy as np
from phantom import generate, families, norm, cross, edges, unit

logs=Path('/logs/verifier')
names=['Target','Excursion','Normal','Strain','Tail']
limits=np.array([[.18,.49,.064,.0081,.42],[.52,.93,.150,.017,1.35],
                 [.52,1.54,.180,.020,1.35],[.29,.72,.108,.0125,.68]])

def evaluate(raw,data):
    X,t,f,ns,M,V,Y,levels,s,fid,w=data
    if len(raw)>2**20 or b'_' in raw:
        raise ValueError('output format or size')
    force,U=np.asarray(raw.split(),float).reshape(2,3*len(X),2)
    if not np.isfinite([force,U]).all() or np.max(np.abs([force,U]))>1e6:
        raise ValueError('field range')
    residual=np.max(abs(M@U-force))
    interior=np.max(abs(force[3*ns:]))
    D=U.T.reshape(2,-1,3)
    A=np.linalg.inv(edges(X,t))
    dets=[]
    stretches=[]
    for h in [0,*levels]:
        F=A@edges(X+D[0]+h*D[1],t)
        dets.extend(np.linalg.det(F))
        stretches.extend(np.linalg.svd(F,compute_uv=False).ravel())
    hard=dict(residual=residual,interior=interior,det_min=min(dets),det_max=max(dets),
              stretch_min=min(stretches),stretch_max=max(stretches))
    failed=[k for k,v in zip(hard,[residual>1e-5,interior>1e-9,min(dets)<.64,
               max(dets)>1.36,min(stretches)<.58,max(stretches)>1.42]) if v]
    err=D-Y
    area=norm(cross(X,f))
    target=[]
    normal=[]
    strain=[]
    for h in (-1,0,1):
        e=err[0]+h*err[1]
        target.extend(norm(np.einsum('ij,ijk->ik',w,e[fid])))
        n=unit(cross(X+Y[0]+h*Y[1],f))
        normal.append(np.average(np.sum(e[f].mean(1)*n,1)**2,weights=area))
        G=A@edges(e,t)
        strain.append(np.average(np.sum(((G+G.transpose(0,2,1))/2)**2,(1,2)),weights=V))
    scores=np.array([np.mean(target),2*np.sqrt(np.mean(norm(err[1])**2)),
                     np.sqrt(np.mean(normal)),np.sqrt(np.mean(strain)),np.percentile(target,95)])
    cap=limits[0 if s<.5 else 1 if s<.8 else 2]
    failed.extend(violations(scores,cap))
    return dict(metrics=dict(zip(names,scores)),limits=dict(zip(names,cap)),sigma=s,physics=hard,failed=failed)

def violations(x,cap):
    return [name for name,a,b in zip(names,x,cap) if not a<=b]

def build(root):
    (root/'src').mkdir()
    src=Path('/workspace')
    if (src/'src').is_symlink():
        raise ValueError('source directory')
    fixed={line.split()[1]:line.split()[0] for line in Path('core.sha256').read_text().splitlines()}
    for name in [*fixed,'src/Model.h','src/ForceModel.cpp','src/ForceDrivenRegistration.cpp']:
        p=src/name
        st=p.lstat()
        if not stat.S_ISREG(st.st_mode) or st.st_size>2**20:
            raise ValueError(name)
        data=p.read_bytes()
        if name in fixed and hashlib.sha256(data).hexdigest()!=fixed[name]:
            raise ValueError('modified '+name)
        (root/name).write_bytes(data)
    # Only the compiler sees sources. No workspace objects or local include paths.
    root.chmod(0o755)
    os.chown(root,65534,65534)
    sp.run(['/usr/bin/make','-j1'],cwd=root,env={'PATH':'/usr/bin:/bin'},timeout=150,
           user=65534,group=65534,extra_groups=[],check=True,stdout=sp.DEVNULL)
    jail=root/'empty'
    jail.mkdir(mode=0o755)
    (root/'register').rename(jail/'register')
    (jail/'register').chmod(0o555)
    return jail

lib=ctypes.CDLL('libseccomp.so.2')
lib.seccomp_init.restype=ctypes.c_void_p
def isolate():
    os.chroot('.')
    os.chdir('/')
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)
    for kind,size in [(resource.RLIMIT_AS,2560<<20),(resource.RLIMIT_FSIZE,1<<20),
                      (resource.RLIMIT_CORE,0)]:
        resource.setrlimit(kind,(size,size))
    ctx=ctypes.c_void_p(lib.seccomp_init(0x7fff0000))
    for call in (b'socket',b'socketpair',b'ptrace',b'kill',b'process_vm_writev',b'setsid',b'setpgid'):
        nr=lib.seccomp_syscall_resolve_name(call)
        if nr>=0 and lib.seccomp_rule_add(ctx,0x50001,nr,0):
            os._exit(125)
    if lib.seccomp_load(ctx):
        os._exit(125)

def run(jail,inp):
    with (jail.parent/'out').open('w+b') as out:
        p=sp.Popen(['/register'],cwd=jail,env={'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},
                   stdin=sp.PIPE,stdout=out,stderr=sp.DEVNULL,start_new_session=True,preexec_fn=isolate)
        try:
            p.communicate(inp,timeout=30)
        finally:
            try:
                os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
        if p.returncode:
            raise ValueError('exit '+str(p.returncode))
        out.seek(0)
        return out.read()

def main(tmp):
    start=time.monotonic()
    cases=[]
    report=dict(cases=cases,families={})
    try:
        jail=build(Path(tmp))
    except Exception as exc:
        report['build_error']=str(exc)[:240]
    report['build_sec']=time.monotonic()-start
    for i in range(12):
        row=dict(id=i,family=families[i//2])
        cases.append(row)
        try:
            if 'build_error' in report:
                raise ValueError('build')
            inp,data=generate(i)
            tic=time.monotonic()
            raw=run(jail,inp)
            row['sec']=time.monotonic()-tic
            row.update(evaluate(raw,data))
        except Exception as exc:
            row['failed']=[type(exc).__name__+': '+str(exc)[:140]]
        row['pass']=not row['failed']
    def count(rows):
        p=sum(x['pass'] for x in rows)
        return {'total':len(rows),'pass':p,'fail':len(rows)-p}
    for fam in families:
        report['families'][fam]=count([x for x in cases if x['family']==fam])
    report['counts']=count(cases)
    pooled={'failed':['incomplete']}
    if all('metrics' in x for x in cases):
        avg=np.mean([list(x['metrics'].values()) for x in cases],0)
        pooled=dict(metrics=dict(zip(names,avg)),limits=dict(zip(names,limits[-1])),failed=violations(avg,limits[-1]))
    report['pooled']=pooled
    (logs/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if not report['counts']['fail'] and not pooled['failed']:
        (logs/'reward.txt').write_text('1.0\n')
