import hashlib
import sys
import time
import tempfile
import subprocess
from pathlib import Path
import types
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import phantom, grade

WORK = Path('/workspace')
SEED = 117049
REPS = 6
LOCK = {'pipeline': ('', '9777b6152f8f8d623c36acc21294952b15dfd4e87fd8e93e01b9a4028f0aa4cc'), 'steering': ('def calibrate(', '5d1e366795dca55d2e71721c0b0a6a7dcca0335a7bb5cb1877ccbd2dbf783dfd'), 'selectivity': ('def excitability(', 'ac6d74c65bfe66092947cc2583bb1ee236d8aa9fafc6856fed9ed621f171fc8f')}


def trusted():
    modules = {}
    for name,(marker,digest) in LOCK.items():
        data = (WORK/(name+'.py')).read_bytes()
        if marker:
            data, sep, tail = data.partition(marker.encode())
            if not sep:
                raise ValueError('Unimplemented calibration stage: '+name)
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError('Changed fixed kernel: '+name)
        if marker:
            module = types.ModuleType(name)
            exec(compile(data,name+'.py','exec'),module.__dict__)
            modules[name] = module
    return modules['steering'], modules['selectivity']


def evaluate(seed):
    started = time.monotonic()
    st,se = trusted()
    from threadpoolctl import threadpool_limits
    threadpool_limits(1, user_api="blas")
    results = []
    print(*grade.NAMES,flush=True)
    for i in range(len(phantom.FAMILIES)):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cases = []
            for k in range(REPS):
                study, truth = phantom.phantom([seed,i,k],i,st,se)
                cases.append((study['branch'],truth))
                np.savez(folder/f'input{k}.npz',**study)
            subprocess.run([sys.executable,'-B','pipeline.py',tmp],cwd=WORK,check=True)
            scores = []
            for k,(branch,truth) in enumerate(cases):
                path = folder/f'out{k}.npz'
                if path.stat().st_size>65536:
                    raise ValueError('oversized output')
                with np.load(path,allow_pickle=False) as result:
                    scores.append(grade.grade(truth,result,branch,st,se))
            results.append(np.mean(scores,axis=0))
            print(f'family {i:02}', *[f'{x:.10f}' for x in results[-1]],flush=True)
    values = np.array(results)
    pooled = values.mean(0)
    risks = values.copy()
    risks[:,2] = (2*values[:,2] + values[:,3])/3
    risks[:,3] = (values[:,2] + 2*values[:,3])/3
    for key,v in [('mean',pooled),('worst',risks.max(0))]:
        print(key,*[f'{x:.10f}' for x in v])
    print('time',round(time.monotonic()-started,2),flush=True)
    return bool((pooled<=grade.POOL).all() and (risks<=grade.LIMIT).all())


if __name__ == '__main__':
    sys.exit(0 if evaluate(SEED) else 1)
