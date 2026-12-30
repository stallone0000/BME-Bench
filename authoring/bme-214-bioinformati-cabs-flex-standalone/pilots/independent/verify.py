import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from evaluate import score
from phantoms import sample, REGIMES, REPEATS

SEED = 3669561365
LIMIT = np.array([.0216, .0219, .0364, .0908])
CEILING = np.array([.0323, .0350, .0605, .1500])


def stage(work):
    for name,(n,digest) in json.loads((ROOT/'manifest.json').read_text()).items():
        path = Path('/workspace')/name
        assert path.is_file() and not path.is_symlink()
        src = path.read_bytes()
        assert hashlib.sha256(src[:n]).hexdigest()==digest, name
        if name not in ('trajectory.py','cluster.py'):
            assert len(src)==n, name
        (work/name).write_bytes(src)


def run_one(proc, data, digest):
    buf = io.BytesIO()
    np.savez(buf,**data)
    raw = buf.getvalue()
    proc.stdin.write(struct.pack('<I',len(raw))+raw)
    proc.stdin.flush()
    n = len(data['reference'])
    s = len(data['bias'])
    count = 2*data['k'] + s*(4*n + n*n + (n-4)*(n-3)//2)
    out = proc.stdout.read(8*count)
    assert len(out)==8*count, 'Missing output'
    digest.update(out)
    return score(data, np.frombuffer(out,dtype='<f8'))


def main(seed):
    start = time.monotonic()
    digest = hashlib.sha256()
    losses = []
    with tempfile.TemporaryDirectory() as tmp:
        stage(Path(tmp))
        proc = subprocess.Popen([sys.executable,'-IB',str(ROOT/'worker.py')],
                                stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd=tmp)
        try:
            for i in range(len(REGIMES)):
                trials = [run_one(proc,sample(i,j,seed),digest) for j in range(REPEATS)]
                losses.append(np.mean(trials,axis=0))
                print(f'R{i+1:02}',*np.sqrt(losses[-1]),flush=True)
            proc.stdin.close()
            assert not proc.stdout.read(1) and proc.wait()==0
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    pooled = np.sqrt(np.mean(losses,0))
    worst = np.sqrt(np.max(losses,0))
    print("pooled",*pooled)
    print("worst",*worst)
    print("digest",digest.hexdigest())
    print("elapsed",time.monotonic()-start)
    return (pooled<=LIMIT).all() and (worst<=CEILING).all()


if __name__=='__main__':
    sys.exit(0 if main(SEED) else 1)
