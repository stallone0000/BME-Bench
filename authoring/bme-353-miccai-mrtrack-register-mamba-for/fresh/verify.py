import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT))
from phantom import make, PITCH, B, N, REGIMES
from evaluate import metrics

SEED = 3037749943
POOL = np.array([.532,2.39,.60,1.61,.238])
WORST = np.array([.758,3.76,.820,2.115,.315])


def check_front():
    for name, digest in [
        ('transhead.py','03073c7ebec5e21bde3fc317a4ab10ee2a67f042c530d60c5094dc44eb1bf962'),
        ('scan.py','f47cb7de472e3325ef71ab83a25b6c65073132bd70805b82ce076d03e0e87e12')
    ]:
        data = (Path('/workspace')/name).read_bytes()
        if name == 'transhead.py':
            data = data.split(b'# === EDITABLE HEAD ===\n',1)[0]
            source = data
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError('Fixed scan changed')
    sys.path.append('/workspace')
    namespace = {}
    exec(compile(source,'transhead.py','exec'),namespace)
    return namespace['Front']


def run(seed):
    import torch
    torch.set_num_threads(1)
    Front = check_front()
    k = len(REGIMES)
    order = np.random.default_rng(seed).permutation(k*B)
    frames, truth = zip(*(make(i,seed) for i in range(k)))
    frames = np.concatenate(frames,axis=1)
    truth = np.concatenate(truth)
    outputs = np.empty((k*B,N,4))
    proc = subprocess.Popen([sys.executable,'-IB',str(ROOT/'worker.py'),str(B),str(N),str(k)],
                            stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        for ids in order.reshape(k,B):
            front = Front()
            last = truth[ids,0]*PITCH
            proc.stdin.write(last.tobytes())
            images = front.forward(frames[0,ids])
            for t in range(N):
                for image in images:
                    proc.stdin.write(image.tobytes())
                proc.stdin.flush()
                # Overlap the fixed scanner with inference. Hold the next
                # frame privately until the worker has committed this output.
                if t+1 < N:
                    images = front.forward(frames[t+1,ids])
                data = proc.stdout.read(32*B)
                if len(data) != 32*B:
                    raise ValueError('Incomplete tracker output')
                p = np.frombuffer(data,dtype='d').reshape(B,4)
                if not np.isfinite(p).all() or np.any(p<0) or np.any(p>PITCH*np.array([111,23]*2)):
                    raise ValueError('Outside imaging field')
                delta = np.linalg.norm(p[:,:2]-last,axis=1)
                if delta.max() > (1.e-6 if t==0 else 7.+1.e-6):
                    raise ValueError('Start or step limit')
                if np.linalg.norm(p[:,:2]-p[:,2:],axis=1).max()>11.+1.e-6:
                    raise ValueError('Lead displacement limit')
                outputs[ids,t] = p
                last = p[:,:2]
        proc.stdin.close()
        if proc.stdout.read(1) or proc.wait()!=0:
            raise ValueError('Worker exit')
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
    scores = np.stack([metrics(out,q) for out,q in zip(np.split(outputs,k),np.split(truth,k))])
    pooled = scores.mean(0)
    ok = bool((pooled<=POOL).all() and (scores<=WORST).all())
    print(json.dumps(dict(scores=scores.tolist(),pool=pooled.tolist(),worst=scores.max(0).tolist(),
                          digest=hashlib.sha256(outputs.tobytes()).hexdigest(),passed=ok)))
    return ok


if __name__=='__main__':
    start = time.monotonic()
    ok = run(SEED)
    print('verify seconds',round(time.monotonic()-start,3))
    sys.exit(0 if ok else 1)
