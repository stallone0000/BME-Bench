import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from phantom import K,L,N,PROFILES,trial,scores

SEED = 26384119
POOL = np.array([.879,.0546,.0263,.047,.0468,.0756])
WORST = np.array([1.12,.0635,.0375,.055,.0549,.0836])
ROOT = Path('/workspace')
LOW = [[-60,53,-50],[-70,75,145]]
HIGH = [[60,115,50],[70,170,256]]


def stage(folder):
    for name, digest in json.loads((HERE/'files.json').read_text()).items():
        p = ROOT/name
        if p.is_symlink() or not p.is_file() or p.stat().st_size>1048576:
            raise ValueError('invalid module '+name)
        content = p.read_bytes()
        if name.endswith('inverse_solver.py'):
            start = content.index(b'    def solve(')
            data = content[:start]
        else:
            data = content
        if digest and hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError('fixed source changed '+name)
        q = folder/name
        q.parent.mkdir(exist_ok=True,parents=True)
        q.write_bytes(content)
    (folder/'worker.py').write_bytes((HERE/'worker.py').read_bytes())
    for q in folder.rglob('*'):
        q.chmod(0o755 if q.is_dir() else 0o644)
    folder.chmod(0o755)


def check(process,inputs,truth,ForwardModel):
    process.stdin.write(b'\x01')
    for x in inputs:
        process.stdin.write(x.tobytes())
    process.stdin.flush()
    blob = process.stdout.read((K+K*L)*6*8)
    flat = np.frombuffer(blob,'<f8')
    r = flat[:K*6].reshape(K,2,3)
    m = flat[K*6:].reshape(K,L,2,3)
    if (not np.isfinite(flat).all() or np.any(r<LOW) or np.any(r>HIGH)
            or np.any(np.linalg.norm(m,axis=-1)>[50.,4000.])):
        raise ValueError('invalid inverse result')
    # Reproject at full aperture in the trusted process from both submitted arrays.
    operator = ForwardModel(torch.as_tensor(inputs[0]/1000))
    projected = operator.forward_linear(torch.as_tensor(r/1000),as_numpy=True)*1.e-3
    return scores(inputs,truth,r,m,projected)


def main(folder):
    stage(folder)
    sys.path.insert(0,str(folder))
    from fmcg.fitting.field_model import ForwardModel
    result = []
    with subprocess.Popen([sys.executable,'-IB','worker.py'],cwd=folder,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                          user=65534,group=65534,extra_groups=[],
                          env=dict(PATH='/usr/bin:/bin',HOME='/tmp',OPENBLAS_NUM_THREADS='2',
                                   MKL_NUM_THREADS='2',OMP_NUM_THREADS='2',TORCH_NUM_THREADS='2')) as p:
        try:
            for g in range(len(PROFILES)):
                rows = [check(p,*trial(SEED,g,j),ForwardModel) for j in range(N)]
                result.append(np.mean(rows,axis=0))
            p.stdin.close()
            if p.stdout.read(1) or p.wait()!=0:
                raise ValueError('invalid worker completion')
        finally:
            if p.poll() is None:
                p.kill()
    table = np.asarray(result)
    pooled = table.mean(0)
    print(json.dumps(dict(regimes=table.tolist(),pool=pooled.tolist(),
                          worst=table.max(0).tolist())))
    return np.all(pooled<=POOL) and np.all(table<=WORST)


if __name__ == '__main__':
    start = time.monotonic()
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as local:
        passed = main(Path(local))
    print('seconds',time.monotonic()-start)
    sys.exit(0 if passed else 1)
