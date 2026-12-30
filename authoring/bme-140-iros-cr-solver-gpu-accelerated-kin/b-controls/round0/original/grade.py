"""Separate trusted mechanical replay. No imports from the submission."""
import hashlib
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from fixtures import case_at, FAMILIES
from physics import respond, geometry, measure, BEND, VEL, ACC, MARGIN

SEED = 74293
PUBLIC = Path('/workspace/arm')
FROZEN = {
    'cc_robot.py':'9d0cf2cfa9e2969206e127d590d6343d8574d2656bd61d27f875accdf3e1ff3b',
    '__init__.py':'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
}
START = {
    'tdcr_robot.py':'6d772ed32f77ac2bfc733fa8c931edd2ed400d6d0ae844027b837eb91b19d2e2',
    'traj_optimizer.py':'84ffe5aab9233f82c26e34493f49206b2b16ec93f7e1063bf429ba22ac10e20b',
}
POOL = np.array([.90,.725,1.13,3.32,15.0])
LOCAL = np.array([1.28,.88,1.39,4.68,24.4])
HARD = np.array([BEND,BEND,VEL,ACC,-MARGIN,-MARGIN,2.26,1.59])
POWER = np.array([4,4,2,2,2])


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(folder):
    package = folder/'arm'
    package.mkdir()
    for src in PUBLIC.rglob('*.py'):
        require(src.is_file() and not src.is_symlink(), 'regular Python files required')
        dest = package / src.relative_to(PUBLIC)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src,dest)
        dest.chmod(0o644)
    for name,sha in FROZEN.items():
        require(digest(package/name)==sha, f'changed fixed kernel {name}')
    for name,sha in START.items():
        require(digest(package/name)!=sha, f'unchanged starter {name}')


def limits():
    resource.setrlimit(resource.RLIMIT_FSIZE, (16<<20,16<<20))
    resource.setrlimit(resource.RLIMIT_AS, (2500<<20,2500<<20))


def run(cases,folder):
    stage(folder)
    folder.chmod(0o755)
    for i,c in enumerate(cases):
        f = folder/f'input{i:03}.npz'
        np.savez(f,**c)
        f.chmod(0o644)
    out = folder/'results.bin'
    out.touch()
    os.chown(out,65534,65534)
    worker = HERE.joinpath('worker.py').read_text()
    subprocess.run([sys.executable,'-I','-B','-c',worker], cwd=folder,
                   user=65534, group=65534, extra_groups=[], preexec_fn=limits,
                   check=True, timeout=510, env={'PATH':'/usr/bin:/bin','HOME':'/tmp',
                   'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
    print('worker RSS KiB',resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    return np.fromfile(out,dtype=np.float64)


def check(data, cases):
    np.set_printoptions(precision=7, suppress=True, linewidth=180)
    require(np.isfinite(data).all(),'nonfinite replay')
    off = 0
    def take(shape):
        nonlocal off
        end = off + int(np.prod(shape))
        v = data[off:end].reshape(shape)
        off = end
        return v
    def compare(expected):
        require(np.max(np.abs(take(expected.shape)-expected))<=1.e-8,
                'inconsistent robot response, cable or geometry')
    scores = []
    passed = True
    for i,c in enumerate(cases):
        n = len(c['position'])
        x = take((n,4,2))
        require(np.abs(x).max() < 1.e6,'command out of range')
        require(np.max(np.abs(x[[0,-1]]-[c['start'],c['goal']]))<=1.e-9,'endpoint')
        q = respond(x,c)
        compare(q)
        compare(respond(np.linspace(c['start'],c['goal'],n),c))
        az = np.arange(3)*2*np.pi/3
        compare((35.-2.4*x@np.array([np.cos(az),np.sin(az)])).cumsum(1))
        p,r = geometry(q)
        compare(p)
        compare(r)
        m, hard = measure(x,c)
        scores.append(m)
        bad = np.flatnonzero(m>LOCAL)
        violations = np.flatnonzero(hard*[1,1,1,1,-1,-1,1,1] > HARD)
        print(f'case {i:02d}',m,hard,'local',bad,'hard',violations)
        passed &= not (len(bad) or len(violations))
    require(off==len(data),'unexpected result size')
    pool = np.mean(np.array(scores)**POWER,axis=0)**(1./POWER)
    print('pool',pool,'failed',np.flatnonzero(pool>POOL))
    return passed and np.all(pool<=POOL)


if __name__=='__main__':
    cases = [case_at(i,SEED) for i in range(len(FAMILIES))]
    with tempfile.TemporaryDirectory() as tmp:
        data = run(cases,Path(tmp))
    print('replay sha256',hashlib.sha256(data.tobytes()).hexdigest())
    sys.exit(0 if check(data,cases) else 1)
