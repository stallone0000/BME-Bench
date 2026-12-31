"""Only numeric observations cross into the submission process."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from phantom import make, REGIMES, BANDS

WORK = Path('/workspace')
BASE = 5531580
REPEATS = 8
POOLED = np.array([.333,.471,.325,.122,.361,.655])
WORST = np.array([.385,.533,.385,.157,.429,.766])


def load_fixed(name, content, digest):
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError('Modified fixed source: '+name)
    module = types.ModuleType(name)
    exec(content,module.__dict__)
    sys.modules[name] = module


def verify():
    code = (WORK/'runner.py').read_bytes()
    sep = b'# === submission ===\n'
    prefix,marker,_ = code.partition(sep)
    load_fixed('runner',prefix+marker,'8cf248f17f6df232388ea06d217eb698c7afbfeaa91381033d63c69b5cf115bf')
    load_fixed('gate',(WORK/'gate.py').read_bytes(),'e792047d44098fe9961c55ad2c5fa8f9c5cf7372c4317498c663af2efd79bb08')
    from score import evaluate
    records = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        path.chmod(0o755)
        (path/'runner.py').write_bytes(code)
        (path/'runner.py').chmod(0o644)
        for j in range(len(REGIMES)):
            folds = [make(BASE+100*k,j) for k in range(REPEATS)]
            payload = io.BytesIO()
            for inputs,_ in folds:
                for arr in inputs:
                    np.save(payload,arr,allow_pickle=False)
            proc = subprocess.run([sys.executable,'-I','-B','-c',(HERE/'worker.py').read_text(),str(REPEATS)],
                                  input=payload.getvalue(),stdout=subprocess.PIPE,check=True,
                                  cwd=tmp,user=65534,group=65534,extra_groups=[])
            batch = np.frombuffer(proc.stdout,'<f8').reshape(REPEATS,192*1025)
            if not np.isfinite(batch).all():
                raise ValueError("Nonfinite output")
            rows = []
            for row,(inputs,truth) in zip(batch,folds):
                x,p = row[:-192].reshape(192,2,2,2,128),row[-192:]
                if abs(x).max()>100 or p.min()<0 or p.max()>1:
                    raise ValueError("Out of range")
                spec = np.fft.rfft(x)
                for b,sl in enumerate(BANDS):
                    spec[:,:,b,:,sl] = 0
                if np.max(abs(spec))>1e-4:
                    raise ValueError("Energy outside target bands")
                rows.append(evaluate(inputs,truth,x,p))
            records.append(rows)
            print('regime',j,np.mean(rows,axis=0),flush=True)
    data = np.array(records)
    reg = data.mean(1)
    avg = reg.mean(0)
    ok = (np.all(avg[:6]<=POOLED) and np.all(reg[:,:6]<=WORST)
          and np.all(data[:,:,6]>=-.04) and avg[6]>=0 and avg[7]>=.20
          and avg[8]<=.05 and np.all(reg[:,8]<=.125))
    print(json.dumps(dict(pooled=avg.tolist(),worst=reg.max(0).tolist(),
                          failures=(reg[:,:6]>WORST).sum(1).tolist(),
                          min_gain=data[:,:,6].min(),records=data.tolist())))
    return ok


if __name__ == '__main__':
    sys.exit(0 if verify() else 1)
