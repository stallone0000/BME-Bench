import hashlib
from pathlib import Path
import sys
import subprocess
import numpy as np
from motion import phantom, REGIMES
from kernels import FeatureExtractWithProcess1, domains, windows

POOL = np.array([.0494, .0157, .0317, .0250, .0363])
LOCAL = np.array([.0725, .0500, .0344, .0500])
COMBINED_C = .0365


def features(x, fs):
    rms, f, p, ac = domains(x, fs)
    peak = ac.sum(axis=1)[:, int(.13*fs):int(.30*fs)+1].max(axis=1)
    band = (f >= 3) & (f <= 8)
    spectrum = np.sqrt(p[:, :, band].sum(axis=1)*(f[1]-f[0]))
    return np.linalg.norm(rms, axis=1), np.sqrt(peak.clip(0)), spectrum


def errors(truth, estimate, fs):
    if not np.isfinite(estimate).all() or np.max(np.linalg.norm(estimate, axis=2)) > 2.0:
        raise ValueError('outside instrument bounds')
    stats = []
    for source, y in zip(truth, estimate):
        ref = FeatureExtractWithProcess1(source, fs)[:, :3]
        a, c, p = features(ref, fs)
        b, d, q = features(y, fs)
        live = a >= .13
        quiet = a <= .04
        # Average over windows, retaining the overlapping segments.
        residual = np.linalg.norm(windows(ref-y, fs), axis=1)
        stats.append([residual.mean(), b[quiet].sum(), quiet.sum(),
                      np.abs(a-b)[live].sum(), live.sum(),
                      np.abs(c-d).mean(), np.linalg.norm(p-q, axis=1).mean()])
    return np.mean(stats, axis=0)


def metrics(rows):
    e, q, nq, a, na, c, p = np.mean(rows, axis=0)
    return np.array([e, q/nq, a/na, c, p])


def verify(seed, count):
    groups = []
    with subprocess.Popen([sys.executable, '-IB', '/workspace/runner.py'],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        for k in range(len(REGIMES)):
            rows = []
            for i in range(count):
                fs, x, truth = phantom(seed, k, i)
                proc.stdin.write(f'{fs} {x.shape[1]}\n'.encode() + x.astype('<f8').tobytes())
                proc.stdin.flush()
                y = np.frombuffer(proc.stdout.read(x.nbytes), '<f8').reshape(x.shape)
                rows.append(errors(truth, y, fs))
            groups.append(rows)
            print(k, metrics(rows), flush=True)
        proc.stdin.close()
        if proc.wait() != 0 or proc.stdout.read(1):
            raise ValueError('worker failure')
    pooled = metrics(np.vstack(groups))
    local = np.array([[e, a + .3*q, c, p] for e, q, a, c, p in map(metrics, groups)])
    ceilings = np.tile(LOCAL, (len(local), 1))
    ceilings[12:, 2] = COMBINED_C
    print('pooled', pooled, 'max', local.max(axis=0))
    return (pooled <= POOL).all() and (local <= ceilings).all()


STARTER = {
    "runner.py": "bcdeed22c4ff59dcee65fd48a9c68e3bd2d562bca3c4bd50ce6021d3c210e0bd",
    "kernels.py": "9b02c3d0940f925f12ea2f533a55919e8313a9bf7f41c88484b9b8c2b0d2bdec",
    "utils_watch.py": "db40210d27874290f9c334435286ccadc89b903c465eb6fb234095d6d22d8d19",
    "activity_combination_loader.py": "c3d94c270de7169ddf79dfc31a743feb738b3e8708714fc869ba0afbb21d6991",
}


def main():
    for name, digest in STARTER.items():
        path = Path('/workspace') / name
        if path.is_symlink() or not path.is_file():
            return False
        unchanged = hashlib.sha256(path.read_bytes()).hexdigest() == digest
        if unchanged != (name in ('runner.py', 'kernels.py')):
            print('integration check failed', name)
            return False
    return verify(345025791, 32)


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
