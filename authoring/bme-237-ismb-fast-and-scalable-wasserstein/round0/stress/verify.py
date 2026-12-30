import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

SEED = 80419527
POOL = np.array([.01625,.00546,.00392,.00968,.00448])
MAX = np.array([.02000,.00620,.00478,.01327,.00512])
BASE = Path('/workspace')
HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE/'lock.json').read_text())


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        root.chmod(0o755)
        (root/'panel').mkdir(mode=0o755)
        for name, digest in LOCK.items():
            source = BASE/name
            if not source.is_file() or source.is_symlink():
                raise ValueError(name)
            content = source.read_bytes()
            if name != 'panel/ot.py' and hashlib.sha256(content).hexdigest()!=digest:
                raise ValueError('frozen file modified: '+name)
            (root/name).write_bytes(content)
            (root/name).chmod(0o644)
        sys.path[:0] = [str(root), str(HERE)]
        from phantoms import generate, REGIMES
        from metrics import evaluate

        dest = root/'output'
        dest.mkdir()
        dest.chmod(0o777)
        args = [sys.executable,'-I','-B',str(root/'run.py')]
        cases = []
        for j in range(3*len(REGIMES)):
            repeat, regime = divmod(j,len(REGIMES))
            case = generate(SEED+repeat,regime)
            cases.append(case)
            src = root/f'{j}.npz'
            np.savez(src,**case[0])
            src.chmod(0o644)
            args.extend([str(src),str(dest/f'{j}.npy')])
        subprocess.run(args, cwd=root, user=65534, group=65534, extra_groups=[],
                       env=dict(os.environ,HOME=str(dest)),check=True,timeout=480)
        rows = []
        for j,case in enumerate(cases):
            path = dest/f'{j}.npy'
            if path.is_symlink() or not path.is_file() or path.stat().st_size>2000000:
                raise ValueError("invalid result file")
            step = np.load(path,allow_pickle=False)
            row = evaluate(*case,step)
            rows.append(row)
        rows = np.array(rows).reshape(3,len(REGIMES),5).mean(0)
        for j,row in enumerate(rows):
            print('regime',j,*row,'violations',np.flatnonzero(row>MAX).tolist())
        pooled = np.mean(np.square(rows),axis=0)**.5
        print('pool',*pooled)
        print('worst',*np.max(rows,axis=0))
        return bool(np.all(pooled<=POOL) and np.all(np.max(rows,axis=0)<=MAX))


if __name__=='__main__':
    sys.exit(0 if main() else 1)
