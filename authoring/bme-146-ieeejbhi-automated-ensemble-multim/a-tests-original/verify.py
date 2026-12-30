import hashlib
import io
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from truth import assess,require
from types import ModuleType

LIMITS = np.array([.000328,.000330,.000330,.000335])
WORST = .000395
SEED = 71015619


def run(seed=SEED):
    start = time.monotonic()
    for line in (HERE/'fixed.sha256').read_text().splitlines():
        expected,path = line.split()
        require(hashlib.sha256(Path('/workspace',path).read_bytes()).hexdigest()==expected,
                'fixed pipeline modified')
    # Only load the two verified inference modules in the scoring process.
    sys.modules['src'] = ModuleType('src')
    sys.modules['src'].__path__ = []
    for key in ('models','panel'):
        name = 'src.' + key
        mod = sys.modules[name] = ModuleType(name)
        path = Path('/workspace/src',key+'.py')
        exec(compile(path.read_bytes(),str(path),'exec'),mod.__dict__)
    from phantom import suite
    torch.manual_seed(42)
    torch.set_num_threads(1)
    scores = []
    child = subprocess.Popen([sys.executable,'-IB',str(HERE/'worker.py')],
                             stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        for case in suite(seed):
            s,i,panel,v,y,x,t,r,m,k = case
            stream = io.BytesIO()
            np.savez(stream,v=v,y=y,x=x.numpy(),t=t.numpy(),r=r,m=m,k=k,
                     **{key:val.numpy() for key,val in panel.state_dict().items()})
            child.stdin.write(str(stream.tell()).encode()+b'\n'+stream.getvalue())
            child.stdin.flush()
            length = int(child.stdout.readline(30))
            require(0<length<1000000,'size')
            out = io.BytesIO(child.stdout.read(length))
            response = [np.load(out,allow_pickle=False) for _ in range(4)]
            require(out.tell()==length,'trailing data')
            scores.append(assess(case,response))
            if i==11:
                print('regime',s+1,'rms',np.sqrt(np.mean(np.square(scores[-12:]),0)),
                      'elapsed',round(time.monotonic()-start,2),flush=True)
    finally:
        child.stdin.close()
        child.terminate()
        child.wait()
    matrix = np.array(scores).reshape(12,12,4)
    regimes = np.sqrt(np.mean(matrix**2,axis=1))
    pooled = np.sqrt(np.mean(matrix**2,axis=(0,1)))
    print('pooled',pooled,'worst',regimes.max(0),'peak',regimes.max())
    print('failed axes',np.sum(regimes>WORST,axis=0),'regimes with >=2 failures',
          np.sum((regimes>WORST).sum(1)>=2))
    print('scores sha256',hashlib.sha256(matrix.tobytes()).hexdigest())
    return bool((pooled<=LIMITS).all() and (regimes<=WORST).all())


if __name__=='__main__':
    sys.exit(0 if run() else 1)
