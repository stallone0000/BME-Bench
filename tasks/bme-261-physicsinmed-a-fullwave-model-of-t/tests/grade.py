import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from phantom import scan, errors

POOL = np.array([.0153,.059,.0159,.0368,.139,3.44])
WORST = np.array([.0172,.0793,.0181,.045,.175,4.07])
REPEATS = 32
SEED = 435619


def grade():
    start = time.monotonic()
    module = Path('/workspace/relaxation_parameters.py')
    prefix = module.read_bytes()
    head, tail = prefix[:14664], prefix[14664:]
    if hashlib.sha256(head).hexdigest() != 'c25979422f42843c150b8c0128dab5aed182980ed2797c37984a8ad645b23413' or not tail.strip():
        raise ValueError("Missing extension or changed numerical library")
    tools = dict(__name__='instrument')
    exec(head,tools)
    bank = tools['spectral_bank']
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work/'module.py').write_bytes(head)
        (work/'extension.py').write_bytes(tail)
        (work/'worker.py').write_bytes((HERE/'worker.py').read_bytes())
        truth = []
        for j in range(12):
            batch,targets = zip(*(scan(bank, SEED, j, r) for r in range(REPEATS)))
            truth.append(targets)
            np.savez(work/f'scan{j}.npz',*map(np.stack,zip(*batch)))
        for item in work.iterdir():
            item.chmod(0o444)
        work.chmod(0o755)
        out = work/'out'
        out.mkdir()
        os.chown(out,65534,65534)

        subprocess.run([sys.executable,'-IB','worker.py'],cwd=tmp,check=True,
                       user=65534,group=65534,extra_groups=[],timeout=540)
        scores = []
        for j,targets in enumerate(truth):
            path = out/str(j)
            if path.is_symlink() or not path.is_file() or path.stat().st_size != REPEATS*144*2*8:
                raise ValueError("Bad output")
            u = np.fromfile(path,dtype=np.float64).reshape(REPEATS,144,2)
            if not (np.isfinite(u).all() and np.min(u)>=0 and np.max(u.sum(-1))<=1+1e-12):
                raise ValueError("Invalid mixture")
            scores.append(np.mean([errors(x,y) for x,y in zip(u,targets,strict=True)],axis=0))
    pooled = np.sqrt(np.mean(scores,axis=0))
    regimes = np.sqrt(scores)
    for i,row in enumerate(regimes):
        print('regime',i,*row)
    print('pool',*pooled)
    print('max',*regimes.max(0))
    print('elapsed',time.monotonic()-start)
    print('peak_bytes',Path('/sys/fs/cgroup/memory.peak').read_text().strip()
          if Path('/sys/fs/cgroup/memory.peak').is_file() else 'unavailable')
    if np.all(pooled<=POOL) and np.all(regimes<=WORST):
        Path('/logs/verifier/reward.txt').write_text('1.0\n')


if __name__ == '__main__':
    grade()
