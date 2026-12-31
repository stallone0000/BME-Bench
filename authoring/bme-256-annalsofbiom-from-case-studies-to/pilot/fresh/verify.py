import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from phantom import CASES, generate
from metrics import score

SEED = 831004592
POOL = np.array([9.04,2.10,20.,.00867,.00795,.760])
CAP = np.array([12.25,2.65,26.4,.0112,.01175,.945])
FIXED = {
    'Dicoms_to_vtk.py': '6af3c3278669feba0d7988cdfaa840fcf639fd7c38971529dde7297bad0d699c',
    'background.py': 'f21fe46b8beb125e1e077d40993032db00e1bfac45efbd542583f1c04ac2c463'
}
START = 'ec0e3e3bddf51e3d25a5e19cc7c7cc2f0c0496ebf1d977f429fc46a7c56f4524'


def evaluate(directory):
    for name in [*FIXED,'utils_registered.py']:
        path = Path('/workspace')/name
        if not path.is_file() or path.is_symlink():
            raise ValueError('missing source')
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != FIXED.get(name,digest):
            raise ValueError('fixed source changed')
        if digest == START:
            raise ValueError('unmodified velocity module')
        (directory/name).write_bytes(data)
    (directory/'worker.py').write_bytes((HERE/'worker.py').read_bytes())
    proc = subprocess.Popen([sys.executable,'-IB','worker.py'],cwd=directory,
                            stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    results = []
    try:
        for case in range(len(CASES)):
            scores = []
            for j in range(8):
                p,truth = generate(case,[SEED,case,j])
                buf = io.BytesIO()

                for key in ('raw','magnitude','venc','spacing','dt','radius','sigma'):
                    np.save(buf,p[key],allow_pickle=False)
                proc.stdin.write(buf.tell().to_bytes(8,'little'))
                proc.stdin.write(buf.getbuffer())
                proc.stdin.flush()
                v = np.frombuffer(proc.stdout.read(truth.nbytes),'<f8').reshape(truth.shape)
                scores.append(score(p,truth,v))
            results.append(np.mean(scores,axis=0))
            print(json.dumps(dict(regime=case,values=results[-1].tolist())),flush=True)
        proc.stdin.close()
        if proc.wait(timeout=10) or proc.stdout.read(1):
            raise ValueError('worker failed')
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
    results = np.array(results)
    avg = results.mean(axis=0)
    print(json.dumps(dict(pool=avg.tolist(),worst=results.max(axis=0).tolist(),
                          failures=(results>CAP).sum(axis=0).tolist())))
    return bool((avg<=POOL).all() and (results<=CAP).all())


if __name__ == '__main__':
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as work:
        passed = evaluate(Path(work))
    print('seconds',round(time.monotonic()-start,3))
    sys.exit(0 if passed else 1)
