import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from phantom import make, PROFILES
from metrics import measure

SEED = 93742811
MEAN = np.array([.0668, .219, .260, .00640, .0359])
WORST = np.array([.0803, .254, .326, .00815, .0560])
LOCK = {
    'src/calibrate.py': 'a95333130a6913f424a6b6351c65e20b1e784a9cd887ef05cce73b24321150b0',
    'sde_lib.py': '7efd3a6f7e731995ce688bc2fa28dbc5f613d759f1edeee84ec393bb81858bdf',
    'utils.py': '79c7fd1d3b560dbf5fe68920a10a308be64d5bff9a793bec8f400d5c0ff77bff',
}


def stage(root):
    (root/'src').mkdir()
    (root/'src/__init__.py').touch()
    for name, digest in LOCK.items():
        source = (Path('/workspace')/name).read_bytes()
        frozen = source if name == 'utils.py' else source.partition(b'# EDIT BELOW\n')[0]
        if hashlib.sha256(frozen).hexdigest() != digest:
            raise ValueError(f'changed fixed code in {name}')
        (root/name).write_bytes(source)


def run(root):
    stage(root)
    proc = subprocess.Popen([sys.executable, '-IB', str(HERE/'worker.py')],
                            cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    scores = []
    digest = hashlib.sha256()
    try:
        path = root/'input.npz'
        for group in range(len(PROFILES)):
            batch = []
            for r in range(8):
                scan, target = make(group, r, SEED)
                np.savez(path, **scan)
                proc.stdin.write((str(path)+'\n').encode())
                proc.stdin.flush()
                def receive(template):
                    buf = proc.stdout.read(template.nbytes)
                    if len(buf) != template.nbytes:
                        raise ValueError('missing reconstruction')
                    digest.update(buf)
                    return np.frombuffer(buf, dtype=template.dtype).reshape(template.shape)
                img = receive(scan['data'])
                pose = receive(scan['monitor'])
                if (not np.isfinite(img).all() or not np.isfinite(pose).all()
                    or np.any(pose[0]) or (abs(pose)>[3,3,np.pi]).any()
                    or np.max(abs(img)) > 4):
                    raise ValueError('invalid output')
                batch.append(measure(scan,target,img,pose))
            scores.append(np.mean(batch,axis=0))
            print(group, scores[-1], flush=True)
        proc.stdin.close()
        if proc.wait(timeout=10) or proc.stdout.read(1):
            raise ValueError('worker protocol')
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    table = np.asarray(scores)
    mean, worst = table.mean(0), table.max(0)
    passed = bool((mean <= MEAN).all() and (worst <= WORST).all())
    return dict(seed=SEED, scores=table.tolist(), mean=mean.tolist(), worst=worst.tolist(),
                failed=(table>WORST).sum(1).tolist(), digest=digest.hexdigest(),
                reward=float(passed))


if __name__ == '__main__':
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as d:
        report = run(Path(d))
    report['seconds'] = round(time.monotonic()-start,3)
    print('REPORT', json.dumps(report),flush=True)
    if report['reward']:
        Path('/logs/verifier/reward.txt').write_text('1.0\n')
