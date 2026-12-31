import os
import sys
import tempfile
import subprocess
import time
from pathlib import Path
sys.path[:0] = ['/opt/reference_api',str(Path(__file__).resolve().parent)]
from phantom import make, scores, SETTINGS, B,L,K
import numpy as np

SEED = 23815788
COUNT = 10
POOL = np.array([0.041, 0.098, 0.17, 0.0375, 0.0605, 0.00457])
MAX = np.array([0.052, 0.1215, 0.217, 0.04745, 0.077, 0.00604])


def run():
    for rel in ('scene/gaussian_model.py','gaussian_renderer/__init__.py'):
        if Path('/workspace',rel).read_bytes()==Path('/opt/reference_api',rel).read_bytes():
            raise ValueError('Required module unchanged: '+rel)
    for rel in ("driver.py","utils/general_utils.py","utils/__init__.py","scene/__init__.py"):
        if Path("/workspace",rel).read_bytes()!=Path("/opt/reference_api",rel).read_bytes():
            raise ValueError("Protected module changed: "+rel)
    rows = []
    ceilings = []
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        proc = subprocess.Popen([sys.executable,'-I','-B','-u',str(Path(__file__).with_name('worker.py'))],
                                stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        try:
            for i in range(len(SETTINGS)):
                cases = []
                for j in range(COUNT):
                    scan, truth = make(i,[SEED,i,j])
                    stem = Path(tmp,'study')
                    np.savez(str(stem)+'.npz',**scan)
                    proc.stdin.write(str(stem)+'\n')
                    proc.stdin.flush()
                    if proc.stdout.readline()!='done\n':
                        raise ValueError('Worker protocol')
                    f = stem.with_suffix('.bin')
                    count = B*L*K+B+2*len(scan['time'])
                    if f.stat().st_size!=8*count:
                        raise ValueError('Wrong data size')
                    data = np.fromfile(f,dtype=np.float64,count=count)
                    f.unlink()
                    p,r,s = np.split(data,[B*L*K,B*L*K+B])
                    p,s = p.reshape(-1,K),s.reshape(-1,2)
                    if not (np.isfinite(data).all() and (p>=0).all() and (p<=.8).all()
                            and (r>=.6).all() and (r<=1.4).all() and (abs(s)<=2).all()):
                        raise ValueError('Nonfinite or out of bounds')
                    cases.append(scores(scan,truth,(p,r,s)))
                cap = MAX.copy()
                if len(scan["time"]) < 18:
                    cap[3:5] = [0.0516, 0.092]
                ceilings.append(cap)
                rows.append(np.mean(cases,axis=0))
                print('regime',i,*rows[-1],flush=True)
        finally:
            proc.stdin.close()
            if proc.poll() is None:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        if proc.returncode:
            raise ValueError('Abnormal worker exit')
    pooled = np.mean(rows,axis=0)
    print('pooled',*pooled)
    print('worst',*np.max(rows,axis=0))
    print('seconds',time.monotonic()-started)
    return np.all(pooled<=POOL) and np.all(np.array(rows)<=np.array(ceilings))

if __name__=='__main__':
    sys.exit(0 if run() else 1)
