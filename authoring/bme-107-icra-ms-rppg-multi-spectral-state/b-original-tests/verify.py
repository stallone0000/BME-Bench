import ast
import hashlib
import io
import struct
import json
import sys
import subprocess
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from phantom import record, PROFILES
from metrics import errors

LIMITS = np.array([.140,.202,.295,.059,1.17,1.59])
WORST = np.array([.186,.299,.460,.115,2.16,2.77])
ROOT = Path('/workspace')
LOG = Path('/logs/verifier')
AXES = ['pulse','increment','contrast','response','rate','swing']


def frozen():
    manifest = json.loads((HERE/'frozen.json').read_text())
    for filename, metadata in manifest.items():
        path = ROOT/filename
        if path.is_symlink() or not path.is_file():
            raise ValueError('missing instrument component')
        raw = path.read_bytes()
        if 'hook' in metadata:
            tree = ast.parse(raw)
            parent = tree if filename=="loader.py" else next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="Reader")
            hooks = [f for f in parent.body if isinstance(f,ast.FunctionDef)
                     and f.name == metadata['hook']]
            if len(hooks)!=1:
                raise ValueError('retain both entry points')
            fn, = hooks
            if hashlib.sha256(ast.dump(fn).encode()).hexdigest()==metadata['starter']:
                raise ValueError('unimplemented '+metadata['hook'])
            fn.body = [ast.Pass()]
            raw = ast.dump(tree).encode()
        if hashlib.sha256(raw).hexdigest()!=metadata['sha']:
            raise ValueError('changes outside editable functions in '+filename)


def receive(worker, shape, low, high):
    count = int(np.prod(shape))
    data = worker.stdout.read(count*8)
    if len(data)!=8*count:
        raise ValueError('submission did not return the expected array')
    x = np.frombuffer(data,dtype='<f8').reshape(shape)
    if not (np.isfinite(x).all() and (x>=low).all() and (x<=high).all()):
        raise ValueError('invalid physical range')
    return x


def evaluate(worker, reader, net):
    losses = np.empty((len(PROFILES),3,6))
    order = np.random.default_rng(761032).permutation(len(PROFILES)*3)
    for idx in order:
        i, j = divmod(int(idx),3)
        s,q,f = record(i,j)
        packet = io.BytesIO()
        np.savez(packet,**s)
        wire = packet.getvalue()
        worker.stdin.write(struct.pack('<I',len(wire)))
        worker.stdin.write(wire)
        worker.stdin.flush()
        p = receive(worker,(160,4),-3,3)
        if np.any(p.std(0)<1.e-6):
            raise ValueError('flat pulse output')
        head = reader.response_of(net,s,p)
        worker.stdin.write(head.astype('<f8').tobytes())
        worker.stdin.flush()
        r = receive(worker,(120,),40,200)
        clean = reader.response_of(net,s,q)
        losses[i,j] = errors(p,r,head,q,f,clean)
    if not np.isfinite(losses).all():
        raise ValueError('nonfinite loss')
    return losses


def main():
    start = time.monotonic()
    frozen()
    sys.path.append(str(ROOT))
    import reader
    net = reader.calibrated()
    worker = subprocess.Popen([sys.executable,'-I','-B',str(HERE/'worker.py')],
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        losses = evaluate(worker, reader, net)
        worker.stdin.close()
        if worker.wait()!=0:
            raise ValueError('submission failed')
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait()
    pooled = losses.mean(axis=(0,1))
    groups = losses.mean(axis=1)
    peak = groups.max(axis=0)
    success = bool(np.all(pooled<=LIMITS) and np.all(peak<=WORST))
    result = dict(axes=AXES, pooled=pooled.tolist(), worst=peak.tolist(),
                  regimes=groups.tolist(), clips=losses.tolist(),
                  pooled_limit=LIMITS.tolist(), regime_limit=WORST.tolist(),
                  elapsed=time.monotonic()-start, passed=success)
    (LOG/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Axes', *AXES)
    print('Pooled', pooled)
    print('Worst', peak)
    print('Regimes over each ceiling', (groups>WORST).sum(0))
    return success


if __name__=='__main__':
    sys.exit(0 if main() else 1)
