import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess as sp
import sys
import tempfile
import time

import numpy as np
from bench import require, setup, specimen, names, fields, errors

start=time.monotonic()
base=Path(sys.argv[1])
work=base/'work'
work.mkdir(mode=0o755)
log=Path('/logs/verifier')
cases=[]
axes=['geometry','flux','porosity','pressure','radial','hoop']
mean=[0.000769, 0.005, 0.0015, 0.00105, 0.00287, 0.0305]
peak=[0.00183, 0.00926, 0.00471, 0.00216, 0.00501, 0.0712]

def record(family,name,ok,**data):
    cases.append(dict(family=family,name=name,**{'pass':bool(ok)},**data))

def restrict():
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    resource.setrlimit(resource.RLIMIT_AS,(2600<<20,)*2)
    resource.setrlimit(resource.RLIMIT_FSIZE,(32<<20,)*2)
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)

def run(args,payload=None):
    with tempfile.TemporaryFile(dir=base) as out:
        proc=sp.Popen(args,cwd=work,stdin=sp.PIPE,stdout=out,stderr=sp.DEVNULL,
                      start_new_session=True,preexec_fn=restrict,
                      env={k:os.environ[k] for k in ['PATH','OMP_NUM_THREADS',
                                                     'MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']})
        try:
            while True:
                require(time.monotonic()-start<565,'deadline')
                try:
                    proc.communicate(json.dumps(payload).encode() if payload is not None else None,timeout=.1)
                    break
                except sp.TimeoutExpired:
                    payload=None
                    # Account for descendants as well as the direct process.
                    rss=0
                    for stat in Path('/proc').glob('[0-9]*/stat'):
                        try:
                            info=stat.read_text().rsplit(')',1)[1].split()
                            if int(info[2])==proc.pid:
                                rss+=int(info[21])*os.sysconf('SC_PAGE_SIZE')
                        except OSError:
                            continue
                    require(rss<3<<30,'memory')
        finally:
            try:
                os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        require(proc.returncode==0,'exit '+str(proc.returncode))
        require(out.tell()<65536,'excess output')
        out.seek(0)
        return out.read()

def build():
    manifest={path:digest for digest,path in
              (line.split() for line in Path('public.sha256').read_text().splitlines())}
    for path in [*manifest,'fit.py','src/NewtonSolver/NewtonSolver.cpp']:
        src=Path('/workspace')/path
        require(src.is_file() and not src.is_symlink() and src.stat().st_size<=1048576,path)
        data=src.read_bytes()
        if path in manifest:
            require(hashlib.sha256(data).hexdigest()==manifest[path],path)
        dst=work/path
        dst.parent.mkdir(parents=True,exist_ok=True)
        dst.write_bytes(data)
        dst.chmod(0o444)
    ref=base/'ref.so'
    sp.run(['g++','-std=c++17','-O3','-DNDEBUG','-shared','-fPIC','-Isrc','-I/usr/include/eigen3',
            'src/System/StateVector.cpp','/tests/physics.cpp','-o',ref],check=True,cwd=work)
    ref.chmod(0o600)
    setup(ref)
    lib=work/'libwall.so'
    lib.touch()
    os.chown(lib,65534,65534)
    # The linker may unlink and recreate its target.
    work.chmod(0o777)
    try:
        run(['sh','build.sh'])
    finally:
        work.chmod(0o755)
    require(lib.is_file() and not lib.is_symlink(),'library')
    os.chown(lib,0,0)
    lib.chmod(0o444)

prefix="""import sys,json,numpy as np
sys.path.insert(0,'.')
c,m,p=json.load(sys.stdin)
"""
fit=prefix+"""import fit
v=np.asarray(fit.identify(c))
if v.shape!=(8,) or v.dtype.kind not in 'iuf': raise ValueError()
sys.stdout.buffer.write(v.astype('float64').tobytes())
"""
solve=prefix+"""import wall
sys.stdout.buffer.write(wall.sweep(c,m,p).tobytes())
"""
def invoke(code,*args):
    return np.frombuffer(run(['python3','-IB','-c',code],args),dtype=float)

def grade():
    build()
    record('integrity','build',True)
    scores=[]
    for i in range(12):
        family=names[i]
        try:
            c,p,ref=specimen(i)
            m=invoke(fit,c,None,None)
            require(m.shape==(8,) and np.isfinite(m).all() and m[-1] in (0,1)
                    and (m[:7]>=[140,6,.8,3,.025,.30,.0013]).all()
                    and (m[:7]<=[280,22,3,7.5,.15,.52,.005]).all(),'material')
            geo={k:c[k] for k in ('a0','b0','n')}
            states=invoke(solve,geo,m.tolist(),p).reshape(8,c['n']+5)
            e=errors(ref,fields(c,m,p,states))
            require(np.isfinite(e).all(),'errors')
            scores.append(e)
            record(family,str(i),np.all(np.array(e)<=peak),errors=dict(zip(axes,e)),
                   failed=[a for a,v,b in zip(axes,e,peak) if v>b])
        except Exception as ex:
            record(family,str(i),False,error=str(ex)[:200])
            if time.monotonic()-start>=565:
                break
    for j,a in enumerate(axes):
        v=float(np.mean(scores,axis=0)[j]) if len(scores)==12 else None
        record('means',a,v is not None and v<=mean[j],value=v,limit=mean[j])
try:
    grade()
except Exception as ex:
    record('integrity','build',False,error=str(ex)[:200])
elapsed=time.monotonic()-start
record('resources','budget',elapsed<=565,seconds=elapsed)
passed=sum(c['pass'] for c in cases)
families={f:all(c['pass'] for c in cases if c['family']==f)
          for f in sorted(set(c['family'] for c in cases))}
result=dict(counts={'total':len(cases),'pass':passed,'fail':len(cases)-passed},
            families=families,cases=cases)
(log/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
if passed==len(cases)==20:
    (log/'reward.txt').write_text('1.0\n')
