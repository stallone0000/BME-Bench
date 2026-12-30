"""Ground truth, independent physical checks, and all-or-nothing grading."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from phantom import case, REGIMES
from quality import assess, targets, coverage, occupancy

SEED = 417596082
REPS = 6
POOL = np.array([.174,.175,.0189,.0427])
LOCAL = np.array([[.183,.189,.0191,.044] if r[3]<=.008 else [.270,.322,.028,.074] for r in REGIMES])
LOCKED = {'pipeline.py': 'a04bf0dc4affd8f86a2ddb4450c19f785200cd08b6fae535445f50b16a4568aa', 'evaluation/metrics.py': '285e4de813c1d415662bb9d38e96f409eb29d9fde4ed415dc5fcc721b9692ac0', 'evaluation/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855', 'preprocessing/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'}
START = {'evaluation/evaluate.py': 'cee21a17ca958d9fd6e9e159b5027a0ab97de576fe40f723fdecf191fbf1ea55', 'preprocessing/norm_ss_coregistration.py': '86eed9d965cc64965a8dbec6e518f7a91de4433b4489e2b2eb5795f69ee77897'}
ROOT = Path('/workspace')


def check_modules():
    def digest(path):
        p = ROOT/path
        if p.is_symlink() or p.resolve()!=p:
            raise ValueError('unexpected file path')
        return hashlib.sha256(p.read_bytes()).hexdigest()
    for p,expected in LOCKED.items():
        if digest(p)!=expected:
            raise ValueError('changed fixed module '+p)
    for p,original in START.items():
        if digest(p)==original:
            raise ValueError('unchanged starter '+p)


def run(proc, inputs):
    proc.stdin.write(b'+')
    for name in ('pre','post','spacing','parameters','centre','baseline','follow','brain','scores'):
        buf = io.BytesIO()
        np.lib.format.write_array(buf,np.ascontiguousarray(inputs[name]),allow_pickle=False)
        proc.stdin.write(buf.tell().to_bytes(4,"little"))
        proc.stdin.write(buf.getbuffer())
    proc.stdin.flush()
    def receive(shape):
        buf = proc.stdout.read(8*int(np.prod(shape)))
        a = np.frombuffer(buf,'<f8').reshape(shape)
        if not np.isfinite(a).all():
            raise ValueError('non-finite output')
        return a
    s = inputs['brain'].shape
    f,g = receive(s+(3,)),receive(s+(3,))
    plans,cov = receive((2,)+s),receive((2,2))
    if np.max(np.abs([f,g]))>25:
        raise ValueError('out of displacement range')
    if not np.array_equal(plans,targets(inputs)):
        raise ValueError('invalid target masks')
    expected = coverage(plans,occupancy(inputs,f))
    if np.max(np.abs(cov-expected))>1e-7:
        raise ValueError('inconsistent coverage')
    return f,g


def verify():
    start = time.monotonic()
    check_modules()
    scores = []
    stamp = hashlib.sha256()
    with ThreadPoolExecutor(max_workers=1) as generator, subprocess.Popen([sys.executable,'-I','-B',str(HERE/'worker.py')],cwd=ROOT,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        try:
            pending = generator.submit(case,SEED,0,0)
            for r in range(len(REGIMES)):
                row = []
                for j in range(REPS):
                    inputs,f0,g0 = pending.result()
                    nr,nj = divmod(r*REPS+j+1,REPS)
                    if nr < len(REGIMES):
                        pending = generator.submit(case,SEED,nr,nj)
                    f,g = run(proc,inputs)
                    for field in (f,g):
                        stamp.update(field.tobytes())
                    metrics = assess(inputs,f0,g0,f,g)
                    if not np.isfinite(metrics).all():
                        raise ValueError('invalid deformation')
                    row.append(metrics.tolist())
                scores.append(row)
                print('regime',r+1,np.mean(row,0).round(7).tolist(),flush=True)
            proc.stdin.close()
            if proc.wait(timeout=10):
                raise RuntimeError('worker failure')
        finally:
            if proc.poll() is None:
                proc.kill()
    values = np.array(scores)
    local = values[:,:,:4].mean(axis=1)
    pooled = local.mean(axis=0)
    guards = [values[:,:,4].max(),values[:,:,5].max(),values[:,:,6].min(),values[:,:,7].max()]
    passed = bool((pooled<=POOL).all() and (local<=LOCAL).all() and guards[0]<=.04
                  and guards[1]<=.085 and guards[2]>=.30 and guards[3]<=2.85)
    print('SUMMARY',json.dumps(dict(passed=passed,pooled=pooled.tolist(),
          regimes=local.tolist(),guards=guards,field_digest=stamp.hexdigest(),
          seconds=round(time.monotonic()-start,3))))
    return passed


if __name__=='__main__':
    sys.exit(0 if verify() else 1)
