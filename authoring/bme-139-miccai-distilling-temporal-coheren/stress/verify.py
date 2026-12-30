import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = Path('/workspace')
SEED = 2632946740
POOLED = [.0755,.0257,.0199,.0775,.183]
WORST = [.174,.031,.0222,.086,.204]
EDITABLE = {'src/utils/ultrasound_flow.py','src/train.py'}


def snapshot(root):
    for line in (HERE/'sources.sha256').read_text().splitlines():
        digest,name = line.split()
        file = ROOT/name
        if not file.is_file() or file.resolve()!=file:
            raise ValueError('missing source')
        contents = file.read_bytes()
        same = hashlib.sha256(contents).hexdigest()==digest
        if same == (name in EDITABLE):
            raise ValueError('integration failure in '+name)
        dst = root/name
        dst.parent.mkdir(exist_ok=True,parents=True)
        dst.write_bytes(contents)
        dst.chmod(0o644)
    for d in (root,root/'src',root/'src/utils'):
        d.chmod(0o755)


def submit(proc,data):
    import numpy as np
    im,L,R,F = data
    for v in (im,L,R[:,:,::-1],F):
        proc.stdin.write(v.tobytes())
    proc.stdin.flush()
    def array(shape,lo,hi):
        raw = proc.stdout.read(int(np.prod(shape))*4)
        x = np.frombuffer(raw,dtype=np.float32).reshape(shape).copy()
        if not (np.isfinite(x).all() and x.min()>=lo and x.max()<=hi):
            raise ValueError("invalid numeric data")
        return x
    return array((9,2,80,96),-24,24),array((10,80,96),0,1)


def run(root):
    import numpy as np
    import torch
    import cv2
    sys.path[:0] = [str(root),str(HERE)]
    from phantom import case,REGIMES
    from measure import evaluate
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    env = dict(PATH=os.environ["PATH"],HOME="/tmp",OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
    proc = subprocess.Popen([sys.executable,'-I','-B','-c',(HERE/'worker.py').read_text()],
                            cwd=root,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                            user=65534,group=65534,extra_groups=[])
    table = {}
    safe = True
    try:
        for i,label in enumerate(REGIMES):
            rows,guards = [],[]
            for j in range(4):
                sample = case(SEED,i,j)
                result = submit(proc,sample[0][0])
                values,checks = evaluate(sample,*result)
                if not np.isfinite(values+checks).all():
                    raise ValueError('nonfinite evaluation')
                rows.append(values)
                guards.append(checks)
            metrics = np.mean(rows,0,dtype=np.float64)
            limits = np.array([np.min(guards,0)[0],*np.max(guards,0)[1:]])
            ok = limits[0]>=.55 and limits[1]<=1.55 and limits[2]<=.10 and limits[3]<=.065
            safe &= bool(ok)
            table[label] = metrics
            print(json.dumps(dict(regime=label,metrics=metrics.tolist(),guards=limits.tolist(),
                                  safe=bool(ok),failed=np.flatnonzero(metrics>WORST).tolist())),flush=True)
        proc.stdin.close()
        if proc.wait(timeout=20)!=0 or proc.stdout.read(1):
            raise ValueError("worker failed")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    rows = np.stack(list(table.values()))
    pooled,worst = rows.mean(0),rows.max(0)
    passed = safe and np.all(pooled<=POOLED) and np.all(worst<=WORST)
    print(json.dumps(dict(pooled=pooled.tolist(),worst=worst.tolist(),safe=safe,passed=bool(passed))))
    return passed


if __name__ == "__main__":
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        snapshot(root)
        passed = run(root)
    print('elapsed',round(time.monotonic()-start,3))
    sys.exit(0 if passed else 1)
