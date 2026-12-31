import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import types

import numpy as np
import torch
from threadpoolctl import threadpool_limits
threadpool_limits(1)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from phantom import stream, PROFILES

HASHES = {'utils/util.py': '995a28fe67f4a1179bf9845f8acec2784879d41a5f3bc7248d91d7d8877ab8cf', 'trainer.py': '961b72643e42a08dd1e2d6d2f36ceb163f1cfb686fd9114a0ddf8392fc6f8bda'}
POOL = np.array([0.015, 0.093, 0.066, 0.305, 0.0355])
CAP = np.array([0.073, 0.1195, 0.0775, 0.478, 0.0515])
N = 16


def fixed(name, path):
    source = (Path('/workspace') / path).read_text()
    left, rest = source.split('# BEGIN EDIT\n')
    _, right = rest.split('# END EDIT\n')
    clean = left + right
    if hashlib.sha256(clean.encode()).hexdigest() != HASHES[path]:
        raise ValueError('Only edit between markers in ' + path)
    module = types.ModuleType(name)
    sys.modules[name] = module
    exec(clean, module.__dict__)
    return module


util = fixed('utils.util', 'utils/util.py')
util.observations = None
core = fixed('trainer', 'trainer.py')


def run(child, seed):
    rows = []
    gains = []
    changed = 0
    max_norm = 0.0
    for idx, profile in enumerate(PROFILES):
        scores = []
        for rep in range(N):
            rng = np.random.default_rng([seed[rep//8], idx, rep%8])
            model = core.RppgEstimatorTrainer()
            for j, (x, a, (p,l,m,e)) in enumerate(stream(rng, profile)):
                data = np.r_[j == 0, x.ravel(), model.student.numpy().ravel(),
                             model.teacher.numpy().ravel()]
                child.stdin.write(data.astype('<f8').tobytes())
                child.stdin.flush()
                w = np.frombuffer(child.stdout.read(240), dtype='<f8')
                if w.size != 30 or not np.isfinite(w).all() or np.linalg.norm(w) > 2:
                    raise ValueError('missing or invalid proposal')
                before = 0.8 * model.student
                max_norm = max(max_norm, np.linalg.norm(w))
                v = model.continue_tta(x, w.reshape(10,3)).ravel()
                changed += int(not torch.equal(before, model.student))
                gain = v @ a
                gains.append(gain)
                if not np.isfinite(v).all():
                    raise ValueError(f'unsafe gain {gain} in regime {idx}')
                y = gain*p + (l + m + e) @ v
                psd = [util.single_psd_hr(torch.tensor(z, dtype=torch.float32), 30, 'psd') for z in (p, y)]
                tv = (psd[0]-psd[1]).abs().sum().item()/2
                scores.append([abs(gain-1), (l@v).std(), (m@v).std(), (e@v).std(), tv])
        rows.append(np.mean(scores,0))
        print(idx, rows[-1].round(6), flush=True)
    rows = np.array(rows)
    pooled = rows.mean(0)
    guards = rows.copy()
    guards[:,0] += 2*rows[:,3]/np.sqrt(300)
    print('RESULT', json.dumps(dict(pool=pooled.tolist(), rows=rows.tolist(), guards=guards.tolist())))
    print('pooled', pooled, 'max', guards.max(0), 'failed regimes', (guards>CAP).any(1).sum())
    print('nonzero updates', changed, 'max proposal norm', max_norm)
    print("gain range", min(gains), max(gains))
    return bool(.2 <= min(gains) and max(gains) <= 1.8 and (guards <= CAP).all() and (pooled <= POOL).all())


if __name__ == '__main__':
    start = time.monotonic()
    torch.set_num_threads(1)
    child = subprocess.Popen([sys.executable, '-IB', str(HERE/'worker.py')],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        ok = run(child, (6042170499387138514, 3045321662194749505))
    finally:
        child.kill()
        child.wait()
    print('elapsed', time.monotonic()-start)
    sys.exit(0 if ok else 1)
