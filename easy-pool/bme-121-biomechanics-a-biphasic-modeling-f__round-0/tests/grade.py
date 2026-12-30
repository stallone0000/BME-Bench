import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
import numpy as np
import bench as B

root=Path(sys.argv[1])
work=root/'build'
src=Path('/workspace')
tests=Path('/tests')
deadline=time.monotonic()+559
peak=0
identify="""import fit,sys,json,numpy as np
v=np.asarray(fit.identify(json.load(sys.stdin)))
if v.shape!=(8,) or v.dtype.kind not in 'iuf': raise ValueError()
print(json.dumps(v.astype(float).tolist(),allow_nan=False))"""
validate="""import wall,sys,json
print(json.dumps(wall.sweep(*json.load(sys.stdin)).tolist(),allow_nan=False))"""

def limit():
    for key,val in [(resource.RLIMIT_AS,2600<<20),(resource.RLIMIT_FSIZE,64<<20),
                    (resource.RLIMIT_CORE,0)]:
        resource.setrlimit(key,(val,val))
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)

def run(args,data=None):
    global peak
    out=root/'stdout'
    with out.open('wb') as f:
        proc=subprocess.Popen(args,cwd=work,stdin=subprocess.PIPE,stdout=f,
            stderr=subprocess.DEVNULL,start_new_session=True,preexec_fn=limit,
            env=dict(PATH='/usr/local/bin:/usr/bin:/bin',HOME='/nonexistent',
                     OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                     PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1'))
        try:
            if data is not None:
                proc.stdin.write(json.dumps(data).encode())
            proc.stdin.close()
            while proc.poll() is None:
                if time.monotonic()>deadline:
                    raise TimeoutError('verification budget')
                usage=0
                for path in Path('/proc').glob('[0-9]*/status'):
                    try:
                        lines=path.read_text().splitlines()
                        if any(l.startswith('Uid:') and l.split()[1]=='65534' for l in lines):
                            usage+=sum(int(l.split()[1]) for l in lines if l.startswith('VmRSS:'))
                    except OSError:
                        continue
                peak=max(peak,usage)
                if usage>=3*1024**2:
                    raise MemoryError('aggregate memory')
                time.sleep(.025)
        finally:
            try:
                os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
    if proc.returncode:
        raise ValueError(f'process exit {proc.returncode}')
    if data is not None:
        if out.stat().st_size>100000:
            raise ValueError('oversized output')
        return json.loads(out.read_bytes())

def prepare():
    work.mkdir(mode=0o755)
    files=dict(line.split()[::-1] for line in (tests/'fixed').read_text().splitlines())
    for name,digest in {**files,'fit.py':None,'src/NewtonSolver/NewtonSolver.cpp':None}.items():
        path=src/name
        if path.resolve()!=path or not path.is_file() or path.stat().st_size>1048576:
            raise ValueError('invalid source '+name)
        data=path.read_bytes()
        if digest and hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError('changed '+name)
        dest=work/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(data)
        dest.chmod(0o444)
    subprocess.run(['g++','-std=c++17','-O3','-DNDEBUG','-fPIC','-shared','-Isrc',
        '-I/usr/include/eigen3','src/System/StateVector.cpp','/tests/ref.cpp',
        'bridge.cpp','/tests/check.cpp','-o',str(root/'ref.so')],cwd=work,check=True)
    B.bind(root/'ref.so')
    # Sticky directory protects the trusted source files during unprivileged linking.
    work.chmod(0o1777)
    run(['sh','build.sh'])
    work.chmod(0o755)
    lib=work/'libwall.so'
    if lib.is_symlink() or not lib.is_file():
        raise ValueError('missing library')
    os.chown(lib,0,0)
    lib.chmod(0o444)

def evaluate(i):
    case,truth=B.specimen(i)
    target=B.fields(case,truth,stride=2)
    base=B.errors(B.fields(case,truth),target)
    m=np.asarray(run(['python3','-sB','-c',identify],case),float)
    if (m.shape!=(8,) or not np.isfinite(m).all() or m[7] not in (0,1)
        or (m[:7]<[140,6,.8,3,.025,.30,.0013]).any()
        or (m[:7]>[280,22,3,7.5,.15,.52,.005]).any()):
        raise ValueError('material domain')
    geom={k:case[k] for k in ('n','a0','b0')}
    y=np.array(run(['python3','-sB','-c',validate],[geom,m.tolist(),B.loads]),float)
    score=B.errors(B.fields(case,m,y),target)/np.maximum(base,1e-12)
    if not np.isfinite(score).all():
        raise ValueError('nonfinite score')
    return score

def counts(rows):
    p=sum(r['pass'] for r in rows)
    return dict(total=len(rows),**{'pass':p,'fail':len(rows)-p})

def main():
    rows=[]
    scores=[]
    try:
        prepare()
        error=None
    except Exception as e:
        error=str(e)
    for i in range(12):
        row={'family':B.families[i//2],'specimen':i,'pass':False}
        try:
            if error is not None:
                raise ValueError(error)
            score=evaluate(i)
            scores.append(score)
            row.update(scores=dict(zip(B.axes,score)),failed=list(np.array(B.axes)[score>B.cap]))
            row['pass']=not row['failed']
        except Exception as e:
            row['error']=str(e)[:200]
            if isinstance(e,(TimeoutError,MemoryError)):
                error=row['error']
        rows.append(row)
    for k,axis in enumerate(B.axes):
        val=float(np.mean(scores,axis=0)[k]) if len(scores)==12 else None
        rows.append({'family':'mean','axis':axis,'value':val,
                     'pass':bool(val is not None and val<=B.mean_cap[k])})
    groups={g:counts([r for r in rows if r['family']==g]) for g in B.families+['mean']}
    result=dict(counts=counts(rows),families=groups,cases=rows,peak_sample_kib=peak)
    Path('results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    if counts(rows)['fail']==0:
        Path('reward.txt').write_text('1.0\n')

main()
