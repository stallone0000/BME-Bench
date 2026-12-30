import io
import subprocess
import sys
import time
from pathlib import Path
import hashlib
import numpy as np
import torch

sys.path[:0] = ['/tests','/workspace']
from phantoms import case, REGIMES
from metrics import audit, score

POOLED = np.array([.0220,.0440,.0245,.0192])
MAXIMUM = np.array([.0375,.0630,.0418,.0330])


def run(proc, index):
    e,t,ids,nets,data = case(index)
    packet = dict(embedding=e, target=t, count=len(ids))
    for key,v in zip(('domain','demo','x','y'),data):
        packet[key] = v.numpy()
    for prefix,module in zip('abc',nets):
        for key,value in module.state_dict().items():
            packet[prefix+key] = value.numpy()
    buf = io.BytesIO()
    np.savez(buf,**packet)
    proc.stdin.write(('%d\n'%buf.tell()).encode())
    proc.stdin.write(buf.getvalue())
    proc.stdin.flush()
    expected = audit(nets,data)
    line = proc.stdout.readline(30)
    assert line, 'extension stopped'
    size = int(line)
    assert 0 < size < 2000000
    with np.load(io.BytesIO(proc.stdout.read(size)),allow_pickle=False) as result:
        chosen,w,*probes = [result['arr_%d'%i] for i in range(6)]
    assert np.array_equal(chosen,ids), 'incorrect source selection'
    assert w.dtype==np.float64
    for i,(observed,ref) in enumerate(zip(probes,expected)):
        assert observed.dtype==np.float64 and observed.shape==ref.shape
        assert np.allclose(observed,ref,atol=2e-9,rtol=2e-8), f'response mismatch {i}'
    return score(expected,data[0].numpy(),data[3].numpy(),w)


def main():
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for entry in Path('/tests/locked').read_text().splitlines():
        digest, path = entry.split()
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    rows = []
    with subprocess.Popen([sys.executable,'-IB','/tests/worker.py'],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        try:
            for i in range(len(REGIMES)):
                row = run(proc,i)
                rows.append(row)
                print('case',i,*row,flush=True)
        finally:
            proc.stdin.close()
            if len(rows)!=len(REGIMES):
                proc.kill()
        assert proc.wait()==0
    pool = np.sqrt(np.mean(np.square(rows),axis=0))
    worst = np.max(rows,axis=0)
    print('rms',*pool)
    print('max',*worst)
    print('elapsed',time.monotonic()-start)
    return np.all(pool<=POOLED) and np.all(worst<=MAXIMUM)

if __name__=='__main__':
    sys.exit(0 if main() else 1)
