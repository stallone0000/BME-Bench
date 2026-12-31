import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path('/workspace')
HERE = Path(__file__).resolve().parent
SEED = 35719
POOL = np.array([.18, .369, .0258, .814, .214, 9.3])
LOCAL = np.array([.221, .438, .0313, .98, .268, 12.0])
FIXED = {
    'modules.py': 'cc48670d3c613c0e3ec940866f4c4f935c3368c45a1fb143cc3b4828dc94ea47',
    'graph.py': '7cdbc71720c4e6b545514f46744c0c92fffee13e237644d58a9efed07d9807e6',
    'measures.py': 'cf2bc037d73d6852991d1e6aa8f2e07594a1d9934556517847a64b6b5f372684',
}


def prepare(trusted, runner):
    for name, digest in FIXED.items():
        payload = (ROOT/name).read_bytes()
        if name == 'modules.py':
            payload, marker, _ = payload.partition(b'# --- posterior extension ---\n')
            if not marker:
                raise ValueError('missing boundary')
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError('changed calibration or measurements')
        (trusted/name).write_bytes(payload)
    for path in ROOT.glob('*.py'):
        if not path.is_symlink() and path.is_file():
            (runner/path.name).write_bytes(path.read_bytes())
    shutil.copyfile(HERE/'worker.py', runner/'_run.py')
    runner.chmod(0o755)
    sys.path[:0] = [str(trusted), str(HERE)]


def evaluate(proc):
    from cohort import COUNT, cohort
    from assess import metrics
    errs, failures = [], []
    for n, (case, target, clock) in enumerate(cohort(SEED)):
        data = io.BytesIO()
        np.savez(data, **case)
        payload = data.getvalue()
        proc.stdin.write(len(payload).to_bytes(4, 'little')+payload)
        proc.stdin.flush()
        raw = proc.stdout.read(60*8)
        if len(raw) != 60*8:
            raise ValueError('incomplete posterior')
        answer = np.frombuffer(raw, dtype='<f8')
        if not np.isfinite(answer).all():
            raise ValueError('nonfinite answer')
        z, offsets = answer[:48].reshape(2, 8, 3), answer[48:].reshape(6, 2)
        row, ok = metrics(case, target, clock, z, offsets)
        if not ok:
            failures.append(n)
        errs.append(row)
    proc.stdin.close()
    if proc.wait(timeout=10):
        raise ValueError('posterior process failed')
    local = np.array(errs).reshape(-1, COUNT, 6).mean(1)
    pooled = local.mean(0)
    passed = not failures and (pooled <= POOL).all() and (local <= LOCAL).all()
    print(json.dumps(dict(pooled=pooled.tolist(), regimes=local.tolist(),
                          invariant_failures=failures, passed=bool(passed))))
    return passed


def main():
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as cache, tempfile.TemporaryDirectory() as work:
        prepare(Path(cache), Path(work))
        with subprocess.Popen([sys.executable, '-I', '-B', '_run.py'], cwd=work,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              user=65534, group=65534, extra_groups=[],
                              env=dict(PATH='/usr/bin:/bin', HOME='/tmp',
                                       OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2',
                                       TORCH_NUM_THREADS='2', OMP_NUM_THREADS='2')) as proc:
            try:
                accepted = evaluate(proc)
            finally:
                if proc.poll() is None:
                    proc.kill()
    print('verification seconds', time.monotonic()-start)
    if accepted:
        Path('/logs/verifier/reward.txt').write_text('1.0\n')


if __name__ == '__main__':
    main()
