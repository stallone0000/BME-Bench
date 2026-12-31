import hashlib
import tempfile
from pathlib import Path
import resource
import struct
import subprocess
import sys
import time
import numpy as np
from itertools import pairwise
from typing import List, Tuple

ROOT = Path('/workspace')
HERE = Path(__file__).resolve().parent
MARK = b'    # --- editable section ---\n'
stage = tempfile.TemporaryDirectory()
MODULES = Path(stage.name)
MODULES.chmod(0o755)
(MODULES/'local').mkdir(mode=0o755)
LOCK = {'local/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855', 'local/clustering.py': 'de99a11094b9168b36071aac3b4fffe608e6b7b8f37442e6b9c619aca051cf6d', 'local/features.py': '140c8f4300f7c80c57379975807244708a10599167a181c43b41a9bdca8ad598', 'local/utils.py': 'afe13ef3ab7f0585e4743034e434fff8240d2cc8db3a5db1ce6df640f94da98f'}
for name, expected in LOCK.items():
    content = blob = (ROOT/name).read_bytes()
    if name.endswith('/clustering.py'):
        blob, body = content.split(MARK)
    if hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError('modified fixed source')
    (MODULES/name).write_bytes(content)
    (MODULES/name).chmod(0o644)
sys.path.insert(0, str(HERE))
sys.path.append(str(MODULES))
from phantom import session, PROFILES, WIDTH

DEV = 427591
LIMIT = np.array([129,.0698,.0298,159,83])
CAP = np.array([178,.096,.035,187,95])


def distance(p, t):
    # Bit-vector unit-cost global edit distance.
    pos = neg = 0
    for v in reversed(t):
        pos = (pos << 1) | int(v)
    masks = (~pos, pos)
    score, top, plus = len(t), 1 << (len(t)-1), -1
    for v in p:
        eq = masks[v]
        xv = eq | neg
        xh = (((eq & plus) + plus) ^ plus) | eq
        ph, mh = neg | ~(xh | plus), plus & xh
        score += bool(ph & top) - bool(mh & top)
        ph, mh = (ph << 1) | 1, mh << 1
        plus, neg = mh | ~(xv | ph), ph & xv
    return score


def get_trial(trial_ids: np.ndarray) -> List[Tuple[int, int]]:
    """
    Get the trials based on the stimuli codes in the .mat file.
    """
    split_indices = np.where(trial_ids[:-1] != trial_ids[1:])[0] + 1
    split_indices = [0] + split_indices.tolist() + [len(trial_ids)]
    return list(pairwise(split_indices))


def compute_trial_based_error(nvad: np.ndarray, vad: np.ndarray, trial_ids: np.ndarray,
                              early_stop: int = 0) -> np.ndarray:
    """
    Compute for each trial the alignment error using the Levenshtein distance. Early stopping criteria is used to
    exclude the period of 1 s of the beep sound in the syllable repetition task.
    """
    result = []
    for start, stop in get_trial(trial_ids=trial_ids):
        p = nvad[start:stop-early_stop]
        t = vad[start:stop-early_stop]
        d = distance(p, t)
        result.append(d * 10)

    return np.array(result, dtype=np.int64)



def metrics(tag, teach, pred, target):
    ids = np.arange(len(tag)) // WIDTH
    alignment = compute_trial_based_error(tag, teach, ids).sum()
    ids = np.arange(len(pred)) // WIDTH
    editing = compute_trial_based_error(pred, target, ids).sum()
    boundary = 0
    count = 0
    for a, b in get_trial(ids):
        truth = np.flatnonzero(target[a:b])
        if truth.size:
            hit = np.flatnonzero(pred[a:b])
            count += 2
            for k in [0,-1]:
                boundary += 10*min(50, abs(hit[k]-truth[k]) if hit.size else 50)
    return np.array([[alignment, (target>pred).sum(), (pred>target).sum(), editing, boundary],
                     [len(tag)//WIDTH, target.sum(), len(target)-target.sum(), len(ids)//WIDTH, count]])


def evaluate(proc, seed):
    results = []
    digest = hashlib.sha256()
    for j in range(len(PROFILES)):
        row = np.zeros((2,5))
        for rep in range(6):
            x,y,z,t,f = session(seed,j,rep)
            proc.stdin.write(struct.pack('<II',len(x),len(t)) + x.tobytes())
            proc.stdin.flush()
            tag = np.frombuffer(proc.stdout.read(len(y)),np.uint8)
            if tag.shape != y.shape or tag.max()>1:
                raise ValueError('bad mask')
            out = bytearray()
            packets = np.column_stack([z.view(np.uint8),f]).tobytes()
            for k in range(0,len(packets),129):
                proc.stdin.write(packets[k:k+129])
                proc.stdin.flush()
                out.extend(proc.stdout.read(1))
                if len(out)!= k//129+1:
                    raise ValueError('missing frame')
            pred = np.frombuffer(out, np.uint8)
            if pred.max()>1 or (pred & f).any():
                raise ValueError('unsafe gate')
            digest.update(tag)
            digest.update(pred)
            row += metrics(tag,y,pred,t)
        results.append(row)
        print(j, (row[0]/row[1]).tolist(),flush=True)
    proc.stdin.close()
    if proc.wait()!=0 or proc.stdout.read(1):
        raise ValueError('worker failure')
    a = np.array(results)
    pooled = a.sum(0)
    ratio = pooled[0]/pooled[1]
    failed = a[:,0]/a[:,1] > CAP
    print("mask digest",digest.hexdigest())
    print("pooled",ratio.tolist(),"breaches",failed.sum(0).tolist())
    return bool((ratio<=LIMIT).all() and not failed.any())


if __name__ == '__main__':
    start = time.monotonic()
    code = f"import sys;sys.path.insert(0,{str(MODULES)!r})\n"+(HERE/'worker.py').read_text()
    with subprocess.Popen(['/usr/bin/python3','-IB','-c',code],user=65534,group=65534,extra_groups=[],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd=MODULES) as proc:
        try:
            passed = evaluate(proc, DEV)
        finally:
            if proc.poll() is None:
                proc.kill()
    print('seconds',time.monotonic()-start,'maxrss KiB self/worker',
          resource.getrusage(0).ru_maxrss,resource.getrusage(-1).ru_maxrss)
    peak = Path('/sys/fs/cgroup/memory.peak')
    if peak.is_file():
        print('peak bytes', peak.read_text().strip())
    if passed:
        Path('/logs/verifier/reward.txt').write_text('1.0\n')
