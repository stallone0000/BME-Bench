import sys
import subprocess
from pathlib import Path
import tempfile
import time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from phantom import fixture, evaluate

POOL = np.array([.272,.88,.058,.65,.123,.0029])
LIMIT = np.array([.318,1.44,.069,.893,.177,.00315,1.59,2.46,1.59,.00525,.73,6.45,7.,.102,.399])


def grade(seed):
    cases = [fixture(i,seed) for i in range(12)]
    with tempfile.TemporaryDirectory() as temp:
        inputs = Path(temp)/'fixtures.npz'
        np.savez(inputs, **{f'{i}_{j}': x for i,(case,_) in enumerate(cases) for j,x in enumerate(case)})
        subprocess.run([sys.executable,'-IB',str(HERE/'worker.py'),str(inputs),temp],
                       cwd='/workspace',check=True,timeout=480)
        rows = []
        for i,(case,plant) in enumerate(cases):
            output = []
            for j in range(3):
                f = Path(temp)/f'{i}_{j}.npy'
                if f.is_symlink() or not f.is_file() or f.stat().st_size>8192:
                    raise ValueError('file')
                output.append(np.load(f,allow_pickle=False))
            rows.append(evaluate(case,plant,output))
        rows = np.array(rows)
        mean = rows[:,:6].mean(0)
        for row in rows:
            print('row',*row)
        print('mean',*mean)
        print('peak',*rows.max(0))
        return bool(np.all(rows<=LIMIT) and np.all(mean<=POOL))


if __name__ == '__main__':
    start = time.monotonic()
    try:
        passed = grade(int(sys.argv[1]) if len(sys.argv)>1 else 218451)
    except Exception:
        import traceback
        traceback.print_exc()
        passed = False
    print('seconds',time.monotonic()-start)
    print('reward',float(passed))
    sys.exit(0 if passed else 1)
