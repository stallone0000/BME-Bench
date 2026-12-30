import hashlib
import json
from pathlib import Path
import resource
import struct
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path('/workspace')
HERE = Path(__file__).resolve().parent
POOL = [2.39e-6,6.04e-5,9.10e-6,1.67e-3]
WORST = [6.78e-6,1.31e-4,2.18e-5,1.94e-3]
SEED = 4044512872


def check_tree():
    hashes = json.loads((HERE/'integrity.json').read_text())
    for name,digest in hashes.items():
        path = ROOT/name
        if path.is_symlink() or not path.is_file():
            raise ValueError('Missing source')
        same = hashlib.sha256(path.read_bytes()).hexdigest() == digest
        if name in ('objective.py','sampling.py'):
            if same:
                raise ValueError('Starter module unchanged: '+name)
        elif not same:
            raise ValueError('Protected file changed: '+name)


def receive(stream, shape):
    size = int(np.prod(shape))*8
    data = stream.read(size)
    if len(data) != size:
        raise ValueError('Incomplete result')
    x = torch.frombuffer(bytearray(data),dtype=torch.float64).reshape(shape)
    if not torch.isfinite(x).all():
        raise ValueError('Nonfinite data')
    return x


def run_case(p,f,budget):
    shape = f.noise.shape
    send,read = p.stdin,p.stdout
    send.write(struct.pack('<4i',*shape[2:],budget))
    for x in (f.noise,f.atlas,f.scale):
        send.write(x.contiguous().numpy().tobytes())
    send.flush()
    count = 0
    while True:
        flag = read.read(1)
        if flag == b'R' and count:
            result = (receive(read,shape),receive(read,f.atlas.shape),receive(read,shape))
            return result,count
        if flag != b'V' or count >= budget:
            raise ValueError('Worker stopped, empty trace or budget exceeded')
        t, = struct.unpack('<d',read.read(8))
        x = receive(read,shape)
        if not 0 <= t <= 1 or x.abs().max() > 32:
            raise ValueError('Invalid field query')
        v,s = f(t,x)
        for value in (v,s):
            send.write(value.contiguous().numpy().tobytes())
        send.flush()
        count += 1


def main():
    check_tree()
    sys.path.extend([str(HERE),str(ROOT)])
    from field import SITES, Field, calibrate, make_block, phantom
    from score import BUDGET, truth, scores
    from haar import dwt_3d
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(2718)
    net,block = calibrate(),make_block()
    rows = []
    safe = True
    program = "import sys\nsys.path.append('/workspace')\n"+(HERE/'worker.py').read_text()
    p = subprocess.Popen([sys.executable,'-I','-B','-c',program],cwd=ROOT,
                         stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        for i in range(len(SITES)):
            f = Field(net,block,phantom(i,SEED+173*i))
            result,count = run_case(p,f,BUDGET)
            ref = truth(f)
            row = scores(f,result,ref)
            mid,image,cost = result
            final = torch.cat(dwt_3d(image),dim=1)
            end_shift = ((final-f.mu)/f.scale-f.noise).abs().max().item()
            mid_shift = ((mid-.9*f.mu)/(.01+(.9*f.scale).square()).sqrt()-f.noise).abs().max().item()
            bounded = max(end_shift,mid_shift) <= 3 and cost.min().item() >= -5
            safe = safe and bounded
            rows.append(row)
            print(json.dumps(dict(case=i,calls=count,bounded=bounded,values=row)),flush=True)
        p.stdin.close()
        if p.wait(timeout=10) != 0:
            raise ValueError('Worker failure')
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
    means = np.mean(rows,axis=0)
    peaks = np.max(rows,axis=0)
    print(json.dumps(dict(pooled=means.tolist(),worst=peaks.tolist())))
    return bool(safe and np.all(means <= POOL) and np.all(peaks <= WORST))


if __name__ == '__main__':
    start = time.monotonic()
    passed = main()
    print('seconds',round(time.monotonic()-start,2),'parent+child peak KiB upper bound',
          sum(resource.getrusage(who).ru_maxrss for who in (0,-1)))
    sys.exit(0 if passed else 1)
