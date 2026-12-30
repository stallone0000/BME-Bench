import hashlib,json,os,resource,signal,stat,subprocess,sys,time
from pathlib import Path
import numpy as np
from cohort import REGIMES,generate,REPS
from metrics import evaluate,summary

root=Path(sys.argv[1])
logs=Path('/logs/verifier')
prefixes={'inheritance':'ff1870f3953770d603a2391f1d7b1e61f16685935c11b6ceed487ba595765950',
          'consistency':'514bc63c3907c8bc980e4b806abf428c23c360e35f1c09bfd29e1b72d3a8b597',
          'panel':'fab801664a79c329d3edf5476e48b6885256a8e101bce03ce6f8361a298457e4'}
def stage():
    for mod,digest in prefixes.items():
        src=Path('/workspace')/(mod+'.py')
        info=src.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size>524288:
            raise ValueError('invalid submission file')
        code=src.read_bytes()
        prefix=code
        if mod!='panel':
            top,line,body=code.partition(b'# EDIT BELOW\n')
            prefix=top+line
            if not body.strip():
                raise ValueError('missing extension')
        if hashlib.sha256(prefix).hexdigest()!=digest:
            raise ValueError('modified protected source '+mod)
        (root/src.name).write_bytes(code)
    (root/'worker.py').write_bytes(Path('worker.py').read_bytes())

def restrict():
    resource.setrlimit(resource.RLIMIT_FSIZE,(33554432,33554432))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)

def run(start):
    for f in root.iterdir():
        f.chmod(0o444)
    root.chmod(0o755)
    env=dict(PATH=os.environ['PATH'],HOME='/tmp',OPENBLAS_NUM_THREADS='1',
             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONHASHSEED='0')
    with (root/'out').open('wb') as out,(root/'errors').open('wb') as err:
        fd=out.fileno()
        proc=subprocess.Popen([sys.executable,'-Bs','worker.py',str(fd),str(len(REGIMES)*REPS)],cwd=root,env=env,
             pass_fds=(fd,),preexec_fn=restrict,start_new_session=True,
             stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=err)
        try:
            while proc.poll() is None:
                if time.monotonic()-start>580:
                    raise TimeoutError('suite timeout')
                try:
                    status=Path(f'/proc/{proc.pid}/status').read_text()
                except FileNotFoundError:
                    break
                for line in status.splitlines():
                    if line.startswith('VmHWM:') and int(line.split()[1])>512*1024:
                        raise MemoryError('worker exceeded 512 MiB')
                time.sleep(.05)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGKILL)
            proc.wait()
    if resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss>512*1024:
        raise MemoryError('worker exceeded 512 MiB')
    if proc.returncode:
        print((root/'errors').read_bytes()[-1200:].decode(errors='replace'))
        raise RuntimeError('worker exit '+str(proc.returncode))

def main():
    start=time.monotonic()
    inputs=[(name,j) for name in REGIMES for j in range(REPS)]
    cases=[dict(name=f'{name}/{j}',passed=False) for name,j in inputs]
    families={name:dict(passed=False) for name in [*REGIMES,'pooled']}
    report=dict(cases=cases,families=families)
    try:
        stage()
        batch=[generate(*key) for key in inputs]
        for i,(raw,_) in enumerate(batch):
            np.savez(root/f'{i}.npz',**raw)
        run(start)
        stats=[]
        with (root/'out').open('rb') as stream:
            for case,(raw,truth) in zip(cases,batch):
                t,n=raw['valid'].shape
                out=[np.fromfile(stream,'<f8',t*n*d).reshape(t,n,d) for d in [2,2,13]]
                score=evaluate(raw,truth,out)
                stats.append(score)
                case.update(passed=True,totals=score.tolist())
            if stream.read(1):
                raise ValueError('trailing worker data')
        for i,name in enumerate(families):
            pooled=name=='pooled'
            scores=summary(stats if pooled else stats[i*REPS:(i+1)*REPS],name)
            families[name].update(scores=scores,passed=all(x['passed'] for x in scores.values()))
    except Exception as exc:
        report['error']=repr(exc)
        print(repr(exc))
    for name,family in families.items():
        cases.append(dict(name=name+'/gates',passed=family['passed']))
    p=sum(c['passed'] for c in cases)
    report.update(counts={'total':len(cases),'pass':p,'fail':len(cases)-p},
                  elapsed=time.monotonic()-start,peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    (logs/'results.json').write_text(json.dumps(report,allow_nan=False)+'\n')
    (logs/'reward.txt').write_text('1.0\n' if p==len(cases) else '0.0\n')
main()
