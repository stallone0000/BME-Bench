import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, '/tests')
from phantom import REGIMES, trial

POOL = np.array([3.35, 4.02, 3.94, .0465, .00964])
WORST = np.array([4.42, 4.82, 4.80, .067, .0134])
MARKER = b'        # EDIT BELOW\n'
DIGEST = json.loads(Path('/tests/manifest.json').read_text())


def modules(folder):
    folder.chmod(0o711)
    # Load only authenticated dynamics in the scoring interpreter.
    for subdir in ('clean','entry'):
        (folder/subdir/'nets').mkdir(parents=True)
    for name, digest in DIGEST.items():
        path = Path('/workspace/nets')/name
        if path.is_symlink() or not path.is_file() or path.stat().st_size>1048576:
            raise ValueError('Module unavailable or too large')
        data = path.read_bytes()
        clean = data
        if name in ('ODE_solver.py','decoder.py'):
            clean, sep, _ = data.partition(MARKER)
            clean += sep
        if hashlib.sha256(clean).hexdigest()!=digest:
            raise ValueError('Immutable code changed in '+name)
        (folder/'entry'/'nets'/name).write_bytes(data)
        (folder/'clean'/'nets'/name).write_bytes(clean + (b'        pass\n' if clean.endswith(MARKER) else b''))
    sys.path.insert(0,str(folder/'clean'))
    from nets.readout import cycles, assemble
    return cycles, assemble


def evaluate(folder):
    cycles, assemble = modules(folder)
    truth, lengths = [], []
    with tempfile.TemporaryFile() as inp, tempfile.TemporaryFile() as out:
        for regime in REGIMES:
            for j in range(3):
                inputs, gt = trial(regime,j)
                truth.append(gt)
                lengths.append(inputs[0].shape[1])
                for arr in inputs:
                    np.save(inp, arr, allow_pickle=False)
        inp.seek(0)
        env = dict(PATH='/usr/bin:/bin',HOME='/nonexistent',OPENBLAS_NUM_THREADS='1',
                   OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
        subprocess.run([sys.executable,'-I','-B','/tests/worker.py',str(len(truth))],
                       env=env,cwd=folder/'entry',stdin=inp,stdout=out,check=True)
        out.seek(0)
        pred = np.frombuffer(out.read(),dtype=np.float64).reshape(np.shape(truth))
    truth = np.array(truth)
    if not (np.isfinite(pred).all() and np.all(abs(pred[:,:,1:])<=1)
            and np.all(pred[:,:,0]>=0) and np.all(pred[:,:,0]<np.array(lengths)[:,None])):
        raise ValueError('Invalid beat or coordinate range')
    z = cycles(np.concatenate([truth,pred]).reshape(-1,3)).reshape(2,*truth.shape[:2],200)
    scores, safety = [], []
    for i,n in enumerate(lengths):
        ref, est = truth[i,:,0],pred[i,:,0]
        x, y = z[:,i]
        wave,t = assemble(ref,x,n)
        guess,u = assemble(est,y,n)
        amplitude = y.max(1)/x.max(1)
        safety.append([np.max(abs(est-ref))*5, np.min(np.diff(est))*5, amplitude.min(), amplitude.max()])
        scores.append([5*np.abs(ref-est).mean(),5*np.abs(np.diff(est-ref)).mean(),
                       5*np.abs(t-u).mean(),np.sqrt(np.mean((wave-guess)**2)),
                       np.sqrt(np.mean((x-y)**2))])
    pooled = np.mean(scores,0)
    by_case = np.mean(np.reshape(scores,(-1,3,5)),axis=1)
    safety = np.array(safety)
    bounds = np.array([safety[:,0].max(),safety[:,1].min(),safety[:,2].min(),safety[:,3].max()])
    safe = bool(np.all(bounds*[1,-1,-1,1] <= [22,-450,-.805,1.195]))
    print(json.dumps(dict(pooled=pooled.tolist(),regimes=by_case.tolist(),
                          extremes=bounds.tolist(),safe=safe)))
    return safe and np.all(pooled <= POOL) and np.all(by_case <= WORST)


if __name__ == '__main__':
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as scratch:
        ok = evaluate(Path(scratch))
    print('elapsed_s', round(time.monotonic()-start,3),
          'peak_kib_self_child',*[resource.getrusage(i).ru_maxrss for i in (0,-1)])
    print('PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)
