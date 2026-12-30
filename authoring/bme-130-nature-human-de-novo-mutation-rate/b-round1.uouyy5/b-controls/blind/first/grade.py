import os,sys,time,hashlib,tempfile,pickle,subprocess,signal,json,stat
from pathlib import Path
start=time.monotonic()
sys.path.insert(0,'/tests')
from generate import *
from score import *

log=Path('/logs/verifier')
cases=[dict(family=stress[j%2+2*c],panel=j,ok=False) for c in range(4) for j in range(180)]
scopes=names+['Pooled']
cases.extend(dict(family=s,axis=k,ok=False) for s in scopes for k in axes)
report=dict(cases=cases)
def stage(folder):
    for f,digest in zip(('panel','consistency','inheritance'),(
        'fab801664a79c329d3edf5476e48b6885256a8e101bce03ce6f8361a298457e4',
        '514bc63c3907c8bc980e4b806abf428c23c360e35f1c09bfd29e1b72d3a8b597',
        'ff1870f3953770d603a2391f1d7b1e61f16685935c11b6ceed487ba595765950')):
        src=Path('/workspace',f+'.py')
        st=src.lstat()
        if not stat.S_ISREG(st.st_mode) or st.st_size>524288: raise ValueError(f)
        data=src.read_bytes()
        prefix=data
        if f!='panel':
            boundary=b'# EDIT BELOW\n'
            prefix=data[:data.index(boundary)+len(boundary)]
            import ast
            tree=ast.parse(data)
            old=ast.parse(prefix)
            protected={node.name for node in old.body if isinstance(node,ast.FunctionDef)}
            for node in ast.walk(tree):
                if getattr(node,'lineno',0)<=len(prefix.splitlines()): continue
                if isinstance(node,ast.FunctionDef) and node.name in protected: raise ValueError(node.name)
                if isinstance(node,ast.Name) and isinstance(node.ctx,ast.Store) and node.id in protected:
                    raise ValueError(node.id)
        if hashlib.sha256(prefix).hexdigest()!=digest: raise ValueError(f+' integrity')
        dest=folder/src.name
        dest.write_bytes(data)
        dest.chmod(0o444)

def run(tmp):
    folder=tmp/'run'
    folder.mkdir(mode=0o755)
    tmp.chmod(0o711)
    stage(folder)
    truth=[]
    with (tmp/'in').open('wb') as inp:
        for k in range(720):
            r,y,z=draw(*divmod(k,180))
            pickle.dump(r,inp,protocol=5)
            truth.append((SimpleNamespace(valid=r.valid,unit=r.unit),y,z))
    env=dict(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
             NUMEXPR_NUM_THREADS='1',PATH='/usr/local/bin:/usr/bin:/bin',HOME=str(folder))
    with (tmp/'in').open('rb') as inp,(tmp/'out').open('wb') as out,(tmp/'err').open('wb') as err:
        p=subprocess.Popen([sys.executable,'-IBc',Path('/tests/worker.py').read_text()],
          cwd=folder,stdin=inp,stdout=out,stderr=err,user=65534,group=65534,extra_groups=[],
          start_new_session=True,env=env)
        peak=0
        try:
            while p.poll() is None:
                for line in Path(f'/proc/{p.pid}/status').read_text().splitlines():
                    if line.startswith('VmHWM:'): peak=max(peak,int(line.split()[1]))
                if peak>524288: raise MemoryError()
                if time.monotonic()-start>580: raise TimeoutError()
                time.sleep(.05)
        finally:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGKILL)
                p.wait()
            import resource
            report.update(peak_kib=max(peak,resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss),
                          worker_exit=p.returncode,elapsed=time.monotonic()-start)
    if p.returncode or report['peak_kib']>524288:
        print((tmp/'err').read_bytes()[-1500:].decode(errors='replace'))
        raise RuntimeError('worker failed')
    sums=np.zeros((4,7))
    with (tmp/'out').open('rb') as stream:
        for k,(r,y,z) in enumerate(truth):
            sums[k//180]+=score(r,y,z,np.fromfile(stream,'d',17*z.size))
            cases[k]['ok']=True
        if stream.read(1): raise ValueError('trailing output')
    for i,x in enumerate([*sums,sums.sum(0)]):
        for j,v in enumerate(metrics(x)):
            cases[720+i*5+j].update(value=v,limit=limits[i,j],ok=bool(v<=limits[i,j]))
    print(np.array([metrics(x) for x in [*sums,sums.sum(0)]]))

try:
    run(Path(sys.argv[1]))
except Exception as exc:
    report['error']=repr(exc)[:500]
    print(report['error'])
def counts(items):
    n=len(items)
    passed=sum(x['ok'] for x in items)
    return {'total':n,'pass':passed,'fail':n-passed}
report.update(counts=counts(cases),families={s:counts([x for x in cases if x['family']==s]) for s in stress+scopes})
print({k:v for k,v in report.items() if k not in ('cases','families')})
(log/'results.json').write_text(json.dumps(report))
if not report['counts']['fail'] and 'error' not in report: (log/'reward.txt').write_text('1.0\n')
