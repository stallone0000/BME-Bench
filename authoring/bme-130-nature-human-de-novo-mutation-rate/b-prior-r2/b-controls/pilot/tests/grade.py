import hashlib, json, os, pickle, resource, shutil, signal, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np
sys.path.insert(0,'/tests')
from generate import REGIMES, chromosome
from score import SCOPES, METRICS, LIMITS, contribution, losses

root=Path(sys.argv[1])
logs=Path('/logs/verifier')
cases=[]
report={'cases':cases}
start=time.monotonic()
def check(family,name,passed=False,**info):
    row=dict(family=family,name=name,**info)
    row['pass']=bool(passed)
    cases.append(row)
    return row

stage=check('integration','source')
runs=[[check(REGIMES[i%8],f'{s}-{i}') for i in range(216)] for s in SCOPES[:4]]
gates=[[check(s,m,limit=lim) for m,lim in zip(METRICS,limits)] for s,limits in zip(SCOPES,LIMITS)]
budget=check('integration','worker')
def verify():
    root.chmod(0o755)
    for name,digest in [('consistency','514bc63c3907c8bc980e4b806abf428c23c360e35f1c09bfd29e1b72d3a8b597'),
        ('inheritance','ff1870f3953770d603a2391f1d7b1e61f16685935c11b6ceed487ba595765950'),
        ('panel','fab801664a79c329d3edf5476e48b6885256a8e101bce03ce6f8361a298457e4')]:
        src=Path('/workspace',name+'.py')
        assert src.is_file() and not src.is_symlink() and src.stat().st_size<=524288
        data=src.read_bytes()
        head,line,tail=data.partition(b'# EDIT BELOW\n')
        assert hashlib.sha256(data if name=='panel' else head+line).hexdigest()==digest
        (root/src.name).write_bytes(data)
    stage['pass']=True
    shutil.copyfile('worker.py',root/'worker.py')
    panels=[]
    with (root/'inputs').open('wb') as f:
        for cohort in range(4):
            for index in range(216):
                data=chromosome(cohort,index)
                panels.append(data)
                pickle.dump(data[0],f,protocol=5)
    (root/'output').touch()
    os.chown(root/'output',65534,65534)
    with (root/'stderr').open('wb') as err:
        proc=subprocess.Popen([sys.executable,'-I','-B','worker.py'],cwd=root,user=65534,group=65534,
            extra_groups=[],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=err,
            start_new_session=True,env=dict(PATH=os.environ['PATH'],HOME='/tmp',OPENBLAS_NUM_THREADS='1',
            OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1'))
        try:
            while proc.poll() is None:
                if time.monotonic()-start>580: raise TimeoutError
                try:
                    for line in Path(f'/proc/{proc.pid}/status').read_text().splitlines():
                        if line.startswith('VmHWM:') and int(line.split()[1])>524288: raise MemoryError
                        if line.startswith('Threads:') and int(line.split()[1])>1: raise RuntimeError('threads')
                except ProcessLookupError: pass
                except FileNotFoundError: pass
                time.sleep(.05)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
            report.update(elapsed=time.monotonic()-start,peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                          exit_code=proc.returncode)
    if proc.returncode:
        print((root/'stderr').read_bytes()[-1800:].decode(errors='replace'))
        raise RuntimeError('worker failed')
    assert report['peak_kib']<=524288
    stats=np.zeros((4,8))
    with (root/'output').open('rb') as f:
        for k,(p,y,e) in enumerate(panels):
            group,index=divmod(k,216)
            pred=[np.fromfile(f,np.float64,e.size*m).reshape(*e.shape,m) for m in (2,2,13)]
            stats[group]+=contribution(p,y,e,*pred)
            runs[group][index]['pass']=True
        assert not f.read(1)
    budget['pass']=True
    for row,totals in zip(gates,[*stats,stats.sum(0)]):
        for gate,value in zip(row,losses(totals)):
            gate.update(value=float(value))
            gate['pass']=bool(value<=gate['limit'])

try: verify()
except Exception as exc:
    report['failure']=type(exc).__name__
    traceback.print_exc()
def counts(rows):
    n=sum(r['pass'] for r in rows)
    return {'total':len(rows),'pass':n,'fail':len(rows)-n}
report.update(counts=counts(cases),families={s:counts([r for r in cases if r['family']==s])
              for s in ['integration',*REGIMES,*SCOPES]})
(logs/'results.json').write_text(json.dumps(report,allow_nan=False))
print(report['counts'])
if not report['counts']['fail'] and 'failure' not in report:
    (logs/'reward.txt').write_text('1.0\n')
