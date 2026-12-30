import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import numpy as np

ROOT = Path('/workspace')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# Import only pinned code in the scoring process. Candidate code runs separately.
def frozen(name, file, digest, marker=None):
    data = (ROOT/file).read_bytes()
    if marker is not None:
        data = data.split(marker)[0]
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'changed protected code in {file}')
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    exec(compile(data,file,'exec'),mod.__dict__)

frozen("MoE.Lora","MoE/Lora.py","81706b066cde579530ff8765fdf775902442db1d1d615563ea97124784580b00",b"    def recover(")
frozen("camera","camera.py","9ab7261f059b443c82f713f94c6c4e3da1a4a3ff245d6d7f1d49c0201335f251")
frozen("MyLoss","MyLoss.py","4c361657d7b16e1694d9adbecf6635d04de4a0bd021248d495059cffa3d6b6ba")
from phantom import DOMAINS, make
from metrics import evaluate

POOL = np.array([.00705,.1265,5.84,.109,.292,.780])
LOCAL = np.array([.0152,.192,9.30,.166,.454,1.16])
PEAK = np.array([.76,3.84,3.92])


def score(directory, worker):
    packet = directory/'sensor.npz'
    result = directory/'answer.npz'
    def run(args):
        np.savez(packet,*args)
        worker.stdin.write(f'{packet} {result}\n')
        worker.stdin.flush()
        if worker.stdout.readline() != 'done\n':
            raise ValueError('measurement failed or unexpected stdout')
        if result.stat().st_size>200000:
            raise ValueError('oversize response')
        with np.load(result,allow_pickle=False) as z:
            out = tuple(z[k] for k in z.files)
        result.unlink()
        return out

    means, maxima = [], []
    for domain in DOMAINS:
        clips, guards = [], []
        for replicate in range(5):
            args, truth = make(domain,replicate)
            out = run(args)
            if not means and not clips:
                if not all(np.array_equal(a,b) for a,b in zip(out,run(args))):
                    raise ValueError('repeatability failure')
            metrics, worst = evaluate(out,truth)
            clips.append(metrics)
            guards.append(worst)
        means.append(np.mean(clips,axis=0))
        maxima.append(np.max(guards,axis=0))
    pooled = np.mean(means,axis=0)
    passed = np.all(pooled<=POOL) and np.all(means<=LOCAL) and np.all(maxima<=PEAK)
    print(json.dumps(dict(regimes=np.array(means).tolist(),maxima=np.array(maxima).tolist(),
                          pooled=pooled.tolist(),passed=bool(passed))),flush=True)
    return passed


with tempfile.TemporaryDirectory() as tmp:
    with subprocess.Popen([sys.executable,'-I','-B',str(HERE/'worker.py')],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,cwd='/workspace') as process:
        try:
            ok = score(Path(tmp),process)
        finally:
            process.stdin.close()
            process.wait(timeout=12)
        sys.exit(0 if ok and process.returncode==0 else 1)
