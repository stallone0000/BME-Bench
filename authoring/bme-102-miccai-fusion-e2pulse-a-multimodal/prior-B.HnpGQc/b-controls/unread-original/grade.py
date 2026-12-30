import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path[:0] = ['/tests','/opt/decoder']
from phantoms import generate
from metrics import scores

AVG = np.array([.112,.0285,.065,2.52,3.45,.074])
WORST = np.array([.154,.042,.093,4.10,4.55,.118])
HARD = np.array([3.65,.92,1])
NAMES = ['wave','slope','spectrum','timing','clock','rebound']
CHECKSUMS = {
    'train_utils/__init__.py':'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
    'train_utils/data_loader.py':'39a4e09fea9bc956eb87c355fe64b5743a2e37334ea884f3905440a57db80570',
    'train_utils/model_handler.py':'d5a51500fb763517eed7073d0df04310b5434b84427182d0e44e60537d798d04',
    'weights.bin':'47141905a7bf4a66b12a3e24e844e1ddead0669f69c842ad6f1588b4b5c5f4f9',
    'decode.py':'c4056397f8bde9d268bf8dfae54f021463d3556e2f56d159affe281fa43117fd',
}


def inputs(child,record):
    stream = io.BytesIO()
    np.savez(stream,**record)
    child.stdin.write(stream.tell().to_bytes(4,'little')+stream.getvalue())
    child.stdin.flush()
    n = len(record['e_value'])
    size = 8*(2*n+5)
    out = child.stdout.read(size)
    if len(out) != size:
        raise ValueError('submission stopped before producing both streams and registration')
    values = np.frombuffer(out, dtype='<f8')
    if not np.isfinite(values).all():
        raise ValueError('nonfinite submission')
    if np.max(abs(values[-5:]))>5:
        raise ValueError('registration outside range')
    return values


def evaluate(child,net,decode):
    table = np.zeros((12,5,len(AVG)))
    safety = np.zeros((12,5,len(HARD)))
    for i in range(12):
        for j in range(5):
            record,y,d = generate(i,j)
            out = inputs(child,record)
            if (i,j) == (0,0):
                first = out
            e,r,estimate = np.split(out,[len(y),2*len(y)])
            p = decode(net,e,r)
            if not np.isfinite(p).all():
                raise ValueError('invalid decoded waveform')
            sc, limits = scores(p,y,estimate,d)
            table[i,j] = sc
            safety[i,j] = limits
    if not np.array_equal(first,inputs(child,generate(0,0)[0])):
        raise ValueError('nondeterministic replay')
    if not np.isfinite(table).all():
        raise ValueError('undefined metrics')
    regimes = table.mean(axis=1)
    pooled = regimes.mean(axis=0)
    maximum = safety.max(axis=(0,1))
    passed = bool((regimes<=WORST).all() and (pooled<=AVG).all() and (maximum<=HARD).all())
    result = dict(axes=NAMES,pooled=pooled.tolist(),regimes=regimes.tolist(),
                  safety=maximum.tolist(),safety_violations=(safety>HARD).sum(axis=(0,1)).tolist(),
                  failed_axes_per_regime=(regimes>WORST).sum(axis=1).tolist(),
                  passed=passed)
    print(json.dumps(result),flush=True)
    return passed


def main():
    for name,expected in CHECKSUMS.items():
        if hashlib.sha256(Path('/opt/decoder',name).read_bytes()).hexdigest()!=expected:
            raise RuntimeError('frozen asset mismatch')
    from decode import load, decode
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(0)
    net=load()
    command=['setpriv','--no-new-privs','--reuid=nobody','--regid=nogroup',
             '--clear-groups','/usr/bin/python3','-IB','/tests/worker.py']
    with subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                          cwd='/workspace') as child:
        try:
            ok = evaluate(child,net,decode)
            child.stdin.close()
            if child.stdout.read(1) or child.wait()!=0:
                raise ValueError('unexpected output or worker failure')
            return ok
        finally:
            if child.poll() is None:
                child.kill()


if __name__=='__main__':
    sys.exit(0 if main() else 1)
