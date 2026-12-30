import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from phantoms import problem
from physics import reference,compare

AXES = ['geometry','flux','porosity','pressure','radial','hoop']
MEAN = np.array([.00142,.00750,.00204,.00160,.00483,.067])
LIMIT = np.array([.00275,.0145,.00495,.00434,.00950,.098])
P = np.array([.85,2.,5.33,10.67,13.33,16.,19.8,21.33])

FIT = """
import json,sys,numpy as np
sys.path.insert(0,'.')
from fit import identify
x = np.asarray(identify(json.load(sys.stdin)),float)
print(json.dumps(x.tolist(),allow_nan=False))
"""
FORWARD = """
import json,sys
sys.path.insert(0,'.')
from wall import sweep
c,m,p = json.load(sys.stdin)
print(json.dumps(sweep(c,m,p).tolist(),allow_nan=False))
"""

def limits():
    resource.setrlimit(resource.RLIMIT_AS,(2600*1024**2,)*2)
    resource.setrlimit(resource.RLIMIT_FSIZE,(32*1024**2,)*2)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))


def run(work,command,payload=None):
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        proc = subprocess.run(command,cwd=work,stdout=out,stderr=err,
                              input=json.dumps(payload).encode(),check=False,
                              user=65534,group=65534,extra_groups=[],preexec_fn=limits)
        if proc.returncode:
            err.seek(0)
            raise RuntimeError(err.read(1600).decode(errors='replace'))
        if payload is not None:
            out.seek(0)
            return np.asarray(json.loads(out.read(128000)),float)


def stage(work):
    hashes = json.loads((HERE/'sources.json').read_text())
    for path in [*hashes, 'src/NewtonSolver/NewtonSolver.cpp','fit.py']:
        src = Path('/workspace')/path
        if not src.is_file() or src.is_symlink() or src.stat().st_size>1024*1024:
            raise ValueError('missing or invalid source '+path)
        data = src.read_bytes()
        if path in hashes and hashlib.sha256(data).hexdigest()!=hashes[path]:
            raise ValueError('modified fixed kernel '+path)
        dest = work/path
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(data)
        dest.chmod(0o644)
    work.chmod(0o755)
    # Compiler output goes to a separate writable directory.
    obj = work/'build'
    obj.mkdir()
    obj.chmod(0o777)
    run(work,['/usr/bin/g++','-std=c++17','-O3','-DNDEBUG','-fPIC','-shared',
              '-Isrc','-I/usr/include/eigen3','src/System/StateVector.cpp',
              'src/NewtonSolver/NewtonSolver.cpp','bridge.cpp','-o','build/libwall.so'])
    shutil.copyfile(obj/'libwall.so',work/'libwall.so')
    shutil.rmtree(obj)


def grade(work):
    stage(work)
    scores = []
    command = ['/usr/bin/python3','-IB','-c']
    for i in range(12):
        case,truth = problem(i)
        m = run(work,command+[FIT],case)
        if not (m.shape==(8,) and np.isfinite(m).all() and m[7] in (0.,1.) and
                np.all(m[:7]>=[140,6,.8,3,.025,.30,.0013]) and
                np.all(m[:7]<=[280,22,3,7.5,.15,.52,.005])):
            raise ValueError('invalid material')
        states = run(work,command+[FORWARD],[case,m.tolist(),P.tolist()])
        if states.shape!=(len(P),case['n']+5) or not np.isfinite(states).all():
            raise ValueError('invalid sweep')
        target = truth,reference(case,truth,P)
        s = compare(case,m,states,P,target)
        if not np.isfinite(s).all():
            raise ValueError('nonfinite metric')
        scores.append(s)
        print('R%02d'%(i+1),*map(float,s),'miss',*[a for a,f in zip(AXES,s>LIMIT) if f],flush=True)
    avg = np.mean(scores,axis=0)
    print('mean',*map(float,avg),'miss',*[a for a,f in zip(AXES,avg>MEAN) if f])
    print('max',*map(float,np.max(scores,axis=0)))
    return bool(np.all(avg<=MEAN) and np.all(np.array(scores)<=LIMIT))


if __name__ == '__main__':
    start=time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        passed=grade(Path(tmp))
    print('elapsed_s',round(time.monotonic()-start,2),'child_peak_KiB',resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    sys.exit(0 if passed else 1)
