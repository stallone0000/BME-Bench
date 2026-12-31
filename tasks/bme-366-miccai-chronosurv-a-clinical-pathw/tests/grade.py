import io
import hashlib
import subprocess
import sys
import time
import types
from pathlib import Path
import numpy as np
import torch
from scipy.stats import kendalltau
from phantom import SITES, FIT, TEST, cohort, followup

ROOT = Path('/workspace')
MARK = b'    # SITE EXTENSIONS\n'
SEED = 239014
LIMIT = np.array([.167, .222, .0248, .0405, .0417])
WORST = np.array([.188, .257, .0312, .0500, .0497])


def frozen():
    src = (ROOT / 'pathway.py').read_bytes()
    base = src[:src.index(MARK) + len(MARK)]
    for data, target in [(base, '5b31e667728fbbda0dfd0919a9f6abe1a17db0b93549b7a497b7fa5023a6749a'), ((ROOT/'relations.py').read_bytes(), 'a64bc46d21e2b022866ad2fcafd0f5361f111932bec3477ab16d86a81d0121c0')]:
        if hashlib.sha256(data).hexdigest() != target:
            raise ValueError('Frozen graph changed')
    module = types.ModuleType('relations')
    exec(compile((ROOT/'relations.py').read_bytes(), 'relations', 'exec'), module.__dict__)
    sys.modules['relations'] = module
    fixed = types.ModuleType('fixed')
    exec(compile(base, 'fixed', 'exec'), fixed.__dict__)
    return fixed.Pathway()


def exchange(worker, inputs, shape):
    for arr in inputs:
        buf = io.BytesIO()
        np.save(buf, arr, allow_pickle=False)
        worker.stdin.write(buf.tell().to_bytes(8, "little"))
        worker.stdin.write(buf.getbuffer())
    worker.stdin.flush()
    raw = worker.stdout.read(int(np.prod(shape))*8)
    x = np.frombuffer(raw, dtype=np.float64).reshape(shape).copy()
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite')
    return x


def rms(x):
    return np.sqrt(np.mean(np.square(x.astype(float))))


def case(site, seed, graph, worker):
    args, contrast, clean, a, b, censor, r = cohort(site, seed)
    mask = args[-1]
    ref_state, true_score = graph.evaluate(clean, mask, contrast)
    latent = a + b*true_score
    stop, event = followup(r, latent[:FIT], censor)
    centers = exchange(worker, args, clean.shape)
    if (centers[~mask] != 0).any() or np.max(np.abs(centers)) > 10:
        raise ValueError('Invalid modality')
    state, score = graph.evaluate(centers, mask, contrast)
    ab = exchange(worker, (score[:FIT], stop, event), (10, 2))
    if (ab < [-7, .2]).any() or (ab > [-.25, 3.]).any():
        raise ValueError('Calibration bounds')
    s = graph.survival(ab[:, 0] + ab[:, 1]*score[FIT:])
    ref = graph.survival(latent[FIT:])
    if not (np.isfinite(s).all() and (s >= 0).all() and (s <= 1).all()
            and (np.diff(s, axis=1) <= 0).all()):
        raise ValueError('Survival invariant')
    # Kendall tau-a with half penalty for equal predicted risk.
    risk, target = -s.sum(1), -ref.sum(1)
    _, counts = np.unique(risk, return_counts=True)
    pairs = TEST*(TEST-1)
    if len(np.unique(target)) != TEST:
        raise ValueError('Unexpected reference tie')
    tau = 0 if len(counts) == 1 else kendalltau(risk, target).statistic * np.sqrt(
        1 - counts.dot(counts-1)/pairs)
    return [rms((centers-clean)[mask]), rms(state-ref_state),
            rms(s[:, :4]-ref[:, :4]), rms(s[:, 4:]-ref[:, 4:]), (1-tau)/2]


def main(seed=SEED):
    start = time.monotonic()
    torch.manual_seed(0)
    torch.set_num_threads(2)
    np.random.seed(0)
    values = []
    graph = frozen()
    cmd = [sys.executable, '-I', '-B', '/tests/worker.py', str(len(SITES))]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        try:
            for site in range(len(SITES)):
                row = np.asarray(case(site, seed, graph, worker))
                values.append(row)
                print('site', site, *row, flush=True)
            if worker.wait() != 0:
                raise RuntimeError('Worker failed')
        finally:
            if worker.poll() is None:
                worker.kill()
    pooled = np.mean(values, axis=0)
    worst = np.max(values, axis=0)
    print('pooled', *pooled)
    print('worst', *worst)
    print('seconds', time.monotonic()-start)
    if np.all(pooled <= LIMIT) and np.all(worst <= WORST):
        print('PASS')
        return 0
    return 1


if __name__ == '__main__':
    sys.exit(main())
