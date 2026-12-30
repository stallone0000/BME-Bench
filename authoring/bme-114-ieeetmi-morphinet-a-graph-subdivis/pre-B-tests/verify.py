"""Grade in a fresh interpreter without importing submitted methods."""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import numpy as np

here = Path(__file__).resolve().parent
root = Path('/workspace')
hooks = {'model/networks.py', 'model/mesh_operations.py'}
manifest = json.loads((here/'manifest.json').read_text())


def stage(dest):
    (dest/'model').mkdir()
    unchanged = []
    for name, expected in manifest.items():
        src = root/name
        if not src.is_file() or src.is_symlink():
            raise ValueError('Missing source file ' + name)
        code = src.read_bytes()
        same = hashlib.sha256(code).hexdigest() == expected
        if name in hooks:
            if same:
                unchanged.append(name)
        elif not same:
            raise ValueError('Protected source changed ' + name)
        (dest/name).write_bytes(code)
    shutil.copyfile(here/'worker.py', dest/'worker.py')
    return unchanged


def grade(dest):
    unchanged = stage(dest)
    sys.path[:0] = [str(here), str(dest)]
    from phantom import case, CASES
    from metrics import safety, scores, low, high, n, names

    # Truth remains in this interpreter. The worker returns fixed-size float64 blocks.
    observations = io.BytesIO()
    suite = []
    for k in range(len(CASES)):
        data, truth = case(k)
        suite.append((data, truth))
        buf = io.BytesIO()
        np.savez(buf, **data)
        observations.write(buf.tell().to_bytes(8, 'little'))
        observations.write(buf.getbuffer())
    result = subprocess.run([sys.executable, '-IB', 'worker.py'], cwd=dest,
                            input=observations.getvalue(), stdout=subprocess.PIPE,
                            check=True, timeout=500)
    count = 7*(n+len(suite[0][1][0]))*3
    values = np.frombuffer(result.stdout, np.float64).reshape(len(suite), count)
    if not np.isfinite(values).all() or abs(values).max() > 23.5:
        raise ValueError('Invalid displacement or component exceeds physical limit')

    pooled = np.array([1.34, .222, .84, .0159, .43, .515])
    worst = np.array([2.03, .304, 1.155, .019, .47, .885])
    rows = []
    ok = not unchanged
    print('Unmodified hooks', unchanged)
    print('Axes', names)
    for k, ((data, truth), row) in enumerate(zip(suite, values)):
        c = row[:21*n].reshape(7,n,3)
        d = row[21*n:].reshape(truth.shape)
        x = data['xyz']
        bounds = np.array([safety(x[:n],c,low),safety(x,d,high)])
        safe = bool((bounds[:,0] >= .30).all() and (bounds[:,1] <= 1.35).all()
                    and (bounds[:,2] <= 23.5).all())
        metrics = scores(data, truth, c, d)
        failed = [name for name,m,b in zip(names,metrics,worst) if not m <= b]
        print(json.dumps(dict(case=k+1, scores=metrics.tolist(),
                              geometry=bounds.tolist(), safe=safe, failed=failed)))
        rows.append(metrics)
        ok = ok and safe and not failed
    mean = np.mean(rows,axis=0)
    failed = [name for name,m,b in zip(names,mean,pooled) if not m <= b]
    print(json.dumps(dict(mean=mean.tolist(), peak=np.max(rows,axis=0).tolist(),
                          pooled_failures=failed)))
    return ok and not failed


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as folder:
        passed = grade(Path(folder))
    print('PASS' if passed else 'FAIL')
    sys.exit(0 if passed else 1)
