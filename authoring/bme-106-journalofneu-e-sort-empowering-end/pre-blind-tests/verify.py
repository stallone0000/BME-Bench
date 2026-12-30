import contextlib
import hashlib
import json
import io
import struct
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from phantom import make, CASES
from metrics import measure, errors

POOLED = np.array([.130, .0595, .0165, .093, .540, .0745])
WORST = np.array([.170, .124, .040, .188, .650, .133])
WORK = Path('/workspace')
FROZEN = {'source.json': '78294c9c3853e6dc0e10166cc251275c377fa97e1d573410ae135df55d7fe06c', 'model.py': '68547b08c6d69d0bf9c9d9d95116d29071b0d426c6132076f712b8be7d20a96f', 'dataset.py': '8bd4c846c8ac0627e98ed3dfb5bdda957d4c26f52fa1ae40affa144b84c08d4b', 'utils.py': 'f8c82cadd8ab8862a1e8c852c4cd5ba757aee78d49e29ec4df4b687d2909ac49'}
MARK = b'    # EDIT BELOW\n'


def load_source(folder):
    # Never import a submission into the scoring interpreter.
    for name, digest in FROZEN.items():
        path = WORK/name
        if path.is_symlink() or not path.is_file():
            raise ValueError(name)
        raw = path.read_bytes()
        if name in ('model.py','dataset.py'):
            (folder/name).write_bytes(raw)
            (folder/name).chmod(0o644)
            start, marker, _ = raw.partition(MARK)
            raw = start+marker
        if hashlib.sha256(raw).hexdigest()!=digest:
            raise ValueError('fixed source changed: '+name)
        if name in ('model.py','utils.py'):
            module = types.ModuleType(path.stem)
            module.__file__ = str(path)
            sys.modules[path.stem] = module
            exec(compile(raw,str(path),'exec'), module.__dict__)
    return sys.modules['utils']


@contextlib.contextmanager
def worker(role, folder):
    env = dict(PATH='/usr/bin:/bin', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', HOME='/nonexistent', LC_ALL='C.UTF-8')
    proc = subprocess.Popen([sys.executable,'-I','-B','-c',(HERE/'worker.py').read_text(),role,str(folder)],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            env=env, cwd=folder, user=65534, group=65534, extra_groups=[])
    def request(shape,*args):
        proc.stdin.write(b'+')
        for a in args:
            b = io.BytesIO()
            np.save(b, a, allow_pickle=False)
            proc.stdin.write(struct.pack('Q',b.tell()))
            proc.stdin.write(b.getbuffer())
        proc.stdin.flush()
        data = proc.stdout.read(int(np.prod(shape))*4)
        output = np.frombuffer(data,dtype='f').reshape(shape).copy()
        if not np.isfinite(output).all():
            raise ValueError('nonfinite '+role)
        return output
    try:
        yield request
    finally:
        proc.kill()
        proc.wait()


def run(folder):
    folder.chmod(0o755)
    core = load_source(folder)
    torch.set_num_threads(1)
    model = core.source_model()
    table = []
    with worker('cal',folder) as estimate, worker('target',folder) as classify:
        for i in range(len(CASES)):
            examples,noise,sites,trace,ref,truth = make(i)
            k = len(examples)
            templates = estimate((k,60,16),examples,noise,sites)
            centers,clips,features = core.acquire(model,torch.from_numpy(trace))
            logits = classify((len(centers),33,k),templates,noise,sites,
                              len(trace),centers,clips,features)
            decoded = core.decode(len(trace),centers,logits)
            table.append(measure(templates,ref,decoded,truth))
    lock = np.stack([errors(r) for r in table])
    pooled = errors(np.sum(table,axis=0))
    passed = bool(np.all(lock<=WORST) and np.all(pooled<=POOLED))
    print(json.dumps(dict(pooled=pooled.tolist(),regimes=lock.tolist(),counts=np.sum(table,0).tolist(),
                          passed=passed)),flush=True)
    return passed


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(dir='/tmp') as folder:
        if not run(Path(folder)):
            sys.exit(1)
