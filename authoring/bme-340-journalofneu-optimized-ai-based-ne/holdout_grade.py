import hashlib
import io
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, '/tests')
from phantom import case, SETTINGS
from metrics import errors

SEED = 756291843
POOL = np.array([.034,.126,.180,.097,.146])
WORST = np.array([.0415,.141,.201,.114,.167])

# The grader only executes the fixed portions of the workspace files.
def fixed(name, digest, extension=False):
    src = Path('/workspace', name+'.py').read_bytes()
    if extension:
        src, sep, rest = src.partition(b'# Estimation extension\n')
        if not sep:
            raise ValueError('missing extension marker in '+name)
    if hashlib.sha256(src).hexdigest() != digest:
        raise ValueError('fixed source changed in '+name)
    module = sys.modules[name] = types.ModuleType(name)
    exec(compile(src,name+'.py','exec'),module.__dict__)
    return module

fixed('prepare_nsddata','3c942e90a73e95f17e1e95a105aa3b4168e297d9ac7b24d3939ae0c5f094b346',True)
fixed('regression_nn','6b5ae1a2156ac587ce09bc001008f6a54ddd49cc60230698773283301ed3e869',True)
fixed('readout','8048d35636aafcd3d97ef0eb63c4aa0ea0298ce20a237afeb88d55d70d841fed')
decode = fixed('pipeline','7dea41c92bc89e730f2a006ebd766359d6a6f951b49d46ab812d89a0c995600c').decode


def run(worker):
    rows = []
    valid = True
    for i in range(len(SETTINGS)):
        group = []
        for j in range(40 if i == 11 else 20):
            data,ht,bt = case(SEED,i,j)
            packet = io.BytesIO()
            np.savez(packet,**data)
            worker.stdin.write(packet.tell().to_bytes(8,'little'))
            worker.stdin.write(packet.getbuffer())
            worker.stdin.flush()
            h,b = [np.frombuffer(worker.stdout.read(ref.nbytes),dtype='<f8').reshape(ref.shape)
                   for ref in (ht,bt)]
            for value, ref in ((h,ht),(b,bt)):
                if value.shape!=ref.shape or not np.isfinite(value).all():
                    raise ValueError('invalid estimate')
            peak = h.argmax(-1)
            valid &= bool(np.max(abs(h[:,:,0]))<=1e-6 and h.min()>=-.85 and h.max()<=1.65
                          and h.max(-1).min()>=.45 and peak.min()>=2 and peak.max()<=10
                          and np.max(abs(b))<=8.)
            group.append(errors(data,h,b,ht,bt,decode))
        row = np.mean(group,axis=0)
        print('group',i,*row,flush=True)
        rows.append(row)
    pooled = np.mean(rows,axis=0)
    worst = np.max(rows,axis=0)
    print('pooled',*pooled)
    print('worst',*worst)
    print('physical',valid)
    return valid and np.all(pooled<=POOL) and np.all(worst<=WORST)


if __name__ == '__main__':
    start = time.monotonic()
    with threadpool_limits(1), subprocess.Popen(
        [sys.executable,'-IB','/tests/worker.py'],cwd='/workspace',
        stdin=subprocess.PIPE,stdout=subprocess.PIPE
    ) as worker:
        try:
            ok = run(worker)
            worker.stdin.close()
            ok = worker.wait(timeout=15)==0 and ok
        finally:
            if worker.poll() is None:
                worker.kill()
    print('elapsed',time.monotonic()-start)
    sys.exit(0 if ok else 1)
