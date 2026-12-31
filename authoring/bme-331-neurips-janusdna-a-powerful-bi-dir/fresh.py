import io
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, '/tests')
from metrics import measure
from suite import make, RUNS

MEAN = np.array([.327, .156, .057, .0655, .234])
MAX = np.array([.648, .251, .098, .116, .328])
SEED = 3
torch.set_num_threads(2)


def submit(proc, data):
    panel, signal, flags, calibration = data
    for x in (panel, signal, flags, *calibration):
        buf = io.BytesIO()
        np.save(buf, x, allow_pickle=False)
        proc.stdin.write(buf.tell().to_bytes(8,"little"))
        proc.stdin.write(buf.getbuffer())
    proc.stdin.flush()
    n, t = signal.shape[:2]
    size = 2*n*t*120*4
    buf = proc.stdout.read(size)
    if len(buf) != size:
        raise ValueError('incomplete answer')
    z = np.frombuffer(buf, np.float32).reshape(2,n,t,120)
    if not (np.isfinite(z).all() and np.abs(z).max() <= 100):
        raise ValueError('invalid logits')
    return z


def audit(proc):
    data, _ = make(3, SEED+23, B=9)
    panel, signal, flags, cal = data
    ref = submit(proc, data)
    if not np.array_equal(ref, submit(proc, data)):
        raise ValueError('non-repeatable output')
    for pivot in (0,17,61,signal.shape[1]-1):
        x = signal.copy()
        x[:, pivot] = np.nan_to_num(x[:, pivot, ::-1]) + .12
        z = submit(proc,(panel,x,flags,cal))
        for k, sl in [(0,slice(None,pivot)),(1,slice(pivot+1,None))]:
            if not np.allclose(z[k,:,sl],ref[k,:,sl],atol=1e-5,rtol=0):
                raise ValueError('directional leakage')
    for i in (1,6):
        z = submit(proc, (panel[i:i+1],signal[i:i+1],flags[i:i+1],cal))
        if not np.allclose(ref[:, i:i+1],z,atol=1e-5,rtol=0):
            raise ValueError('read coupling')
    print('audit OK', flush=True)


def grade(proc, fusion):
    audit(proc)
    rows = []
    for k in range(len(RUNS)):
        data, truth = make(k, SEED)
        streams = submit(proc, data)
        hidden = torch.from_numpy(np.concatenate(streams, axis=1))
        logits = fusion(hidden).numpy()
        rows.append(measure(data, truth, logits))
        print('regime', k, *rows[-1], flush=True)
        del streams, hidden, logits
    avg = np.mean(rows,axis=0)
    worst = np.max(rows,axis=0)
    print('mean', *avg)
    print('max', *worst)
    return np.all(avg<=MEAN) and np.all(worst<=MAX)


def main():
    start = time.monotonic()
    source = Path('/workspace/model.py').read_bytes()
    prefix = source[:4724]
    if hashlib.sha256(prefix).hexdigest() != '454d43df58137075dea68ae003ba360fe4fd577e20c836119d7fd92fb7f1c951':
        raise ValueError('modified fixed trunk')
    fixed = {}
    exec(prefix + b'        pass\n',fixed)
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp)
        (run/'model.py').write_bytes(source)
        (run/'worker.py').write_bytes(Path('/tests/worker.py').read_bytes())
        run.chmod(0o755)
        for path in run.iterdir():
            path.chmod(0o644)
        with subprocess.Popen([sys.executable, '-I', '-B','worker.py'], cwd=tmp,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              user=65534, group=65534, extra_groups=[]) as proc:
            try:
                result = grade(proc, fixed['Fusion']())
            finally:
                proc.kill()
    print('seconds after imports',time.monotonic()-start)
    return result


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
