import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from phantom import make, SETTINGS

FIXED = {
    'data_provider/uea.py':'47f7e795f85ba10890db24357a32535f5f8b139d33c09388207fe90539316945',
    'layers/ERP_Feature.py':'9d2ea6ab258454c872b1986527cbf83b92ae4958784b9a48b6533d109d99a387',
    'models/ERPFeatures.py':'36489ebb81874203dd43bc47dc2646e5fd999c21506f0e4209e3375b19f93422'}
MARK = b'# === editable extension ===\n'
BLOCKS = 6
POOL = np.array([.279,.273,42.1,.164,.254,.225])
WORST = np.array([.313,.292,49.6,.183,.301,.264])

def stage(base):
    for name,digest in FIXED.items():
        raw = (Path('/workspace')/name).read_bytes()
        fixed = raw if name.startswith('data_provider/') else raw[:raw.index(MARK)+len(MARK)]
        if hashlib.sha256(fixed).hexdigest()!=digest:
            raise ValueError('modified fixed pipeline: '+name)
        for sub,body in [('trusted',fixed),('submission',raw)]:
            dest = base/sub/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            (dest.parent/'__init__.py').touch()
            dest.write_bytes(body)
    sys.path.insert(0,str(base/'trusted'))

def run(seed,base):
    from scores import metrics
    worker = [sys.executable,'-I','-B',str(ROOT/'worker.py'),str(base/'submission'),str(BLOCKS*len(SETTINGS))]
    proc = subprocess.Popen(worker,cwd=base/'submission',stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    rows = []
    try:
        for j in range(len(SETTINGS)):
            scores = []
            for b in range(BLOCKS):
                (x,gap,rest,atlas,labels),truth = make(seed,j,b)
                proc.stdin.write(f'{gap}\n'.encode())
                for a in (x,rest,atlas,labels):
                    proc.stdin.write(a.astype('<f8',copy=False).tobytes())
                proc.stdin.flush()
                def read(shape):
                    return np.frombuffer(proc.stdout.read(8*np.prod(shape)),dtype='<f8').reshape(shape)
                y = read((144,2,200,8))
                p = read((144,2))
                scores.append(metrics(y,p,*truth))
            rows.append(np.mean(scores,axis=0))
            print("Completed regime",j+1,flush=True)
        proc.stdin.close()
        if proc.wait(timeout=20):
            raise RuntimeError('model worker failed')
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    a = np.stack(rows)
    mean = a.mean(0)
    ok = bool((mean<=POOL).all() and (a<=WORST).all())
    print(json.dumps(dict(regimes=a.tolist(),pool=mean.tolist(),worst=a.max(0).tolist(),
                          failed=(a>WORST).astype(int).tolist(),passed=ok)),flush=True)
    return ok

if __name__=='__main__':
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        stage(Path(tmp))
        passed = run(355,Path(tmp))
    print('Elapsed seconds',round(time.monotonic()-start,2))
    sys.exit(0 if passed else 1)
