import hashlib
import json
import sys
import subprocess
import tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
SEED = 39271
POOLED = [.132,.210,.340,.078,.066]
WORST = [.154,.237,.369,.096,.0715]


def grade(tmp):
    engine = tmp/'engine'
    candidate = tmp/'candidate'
    data = tmp/'data'
    for path in (engine,candidate,data):
        path.mkdir()
    for name,(size,digest,editable) in json.loads((ROOT/'manifest.json').read_text()).items():
        source = (Path('/workspace')/name).read_bytes()
        frozen = source[:size] if editable else source.rstrip()
        if hashlib.sha256(frozen).hexdigest()!=digest:
            raise ValueError(f'changed fixed code in {name}')
        (engine/name).write_bytes(frozen+b'\n')
        (candidate/name).write_bytes(source)

    sys.path[:0] = [str(engine),str(ROOT)]
    from phantom import case, metrics, PROTOCOLS
    from system_cbct import check
    import torch
    torch.manual_seed(0)
    torch.set_num_threads(1)
    cases = []
    for k in range(len(PROTOCOLS)):
        for rep in range(16):
            scan, *truth = case(SEED,k,rep)
            np.savez(data/f'{len(cases)}.npz',**vars(scan))
            cases.append(truth)

    subprocess.run([sys.executable,'-IB',str(ROOT/'worker.py'),str(candidate),str(data),
                    str(len(cases))],cwd=candidate,check=True)
    rows = []
    for i,(clean,truth,dense) in enumerate(cases):
        def read(key,shape,limit):
            path = data/f'{key}{i}.npy'
            if path.stat().st_size>8*np.prod(shape)+256:
                raise ValueError('invalid output size')
            return check(np.load(path,allow_pickle=False),shape,limit)
        rows.append(metrics(clean,truth,dense,read('views',clean.shape,2.),
                            read('field',truth.shape,.03)))
    values = np.array(rows).reshape(len(PROTOCOLS),16,5).mean(1)
    pooled = values.mean(0)
    worst = values.max(0)
    m = np.array([p[0] for p in PROTOCOLS])
    by_count = [float(values[m==n,4].mean()) for n in (6,8,10)]
    worst[4] = max(by_count)
    print(json.dumps(dict(regimes=values.tolist(),pooled=pooled.tolist(),
                          worst=worst.tolist(),dense_by_count=by_count,failed=(values[:,:4]>WORST[:4]).sum(1).tolist())))
    return bool(np.all(pooled<=POOLED) and np.all(worst<=WORST))


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as root:
        passed = grade(Path(root))
    sys.exit(0 if passed else 1)
