import hashlib
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
import types
import numpy as np

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))

# Load only the frozen projection code in this process.
HASHES = {'integral_transform': '2c82312872941aabaa3b7e8a24b473c7bed6de14d14e3160fd4739d125639212', 'predict': 'c7ad64ede19071938a1d99cbd32f2b0c17a4347838592618d3527d3b9214a3a6'}
for name, digest in HASHES.items():
    path = Path('/workspace') / (name + '.py')
    prefix, marker, tail = path.read_bytes().partition(b'# EDIT BELOW\n')
    if not marker or hashlib.sha256(prefix).hexdigest() != digest:
        raise ValueError(f'changed protected section in {name}')
    if name == 'integral_transform':
        module = types.ModuleType(name)
        exec(compile(prefix,str(path),'exec'), module.__dict__)
        sys.modules[name] = module

from phantom import make, simulate, REGIMES

AXES = ['material','baseline','paced','peaks','false','miss']
POOL = np.array([1.15,.24,.255,.36,1.85,1.55])
LIMIT = np.array([2.23,.64,.77,1.07,4.35,4.90])


def check(cond, message):
    if not cond:
        raise ValueError(message)


def score(path, c, hidden):
    f,d,B,t,labels = hidden
    size = 8+labels.size+B.size+t.size
    check(path.is_file() and not path.is_symlink() and path.stat().st_size == size*8, 'output size')
    raw = np.fromfile(path,dtype='<f8',count=size)
    check(len(raw)==size and np.isfinite(raw).all(),'non-finite or incomplete')
    focus,lead = raw[:2]
    fit = raw[2:8]
    picks,coeff,maps = np.split(raw[8:],[labels.size, labels.size+B.size])
    picks,coeff,maps = picks.reshape(labels.shape),coeff.reshape(B.shape),maps.reshape(t.shape)
    check(focus in c['foci'] and lead in c['leads'], 'inaccessible site')
    check(np.isin(picks,[-1,0,1,2]).all(), 'bad index')
    check(((fit>=.1)&(fit<=2)).all(),'conductivity bounds')
    check(np.max(abs(coeff-B))<=1e-7,'edge coefficients')
    ref = simulate(c,B,fit,int(focus))
    check(np.max(abs(maps-ref))<=1e-5,'inconsistent activation')
    k = np.flatnonzero(c['leads']==lead)[0]+1
    check(maps[k].max()<=maps[1:].max(axis=1).min()+1e-5,'predicted choice')
    regret = t[k].max()-t[1:].max(axis=1).min()
    hit = ((picks==labels)&(labels>=0)).sum()
    e = np.abs(maps-t)
    metrics = [100*np.mean(np.log(fit/d)**2)**.5,
               100*e[0].sum()/t[0].sum(),100*e[k].sum()/t[k].sum(),
               np.mean((maps[1:].max(1)-t[1:].max(1))**2)**.5,
               100*(1-hit/max(1,(picks>=0).sum())),
               100*(1-hit/(labels>=0).sum())]
    return np.array(metrics), int(focus != f), regret


def render(values):
    return ' '.join(f'{v:.9f}' for v in values)


def main():
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as temp:
        rows = []
        for i in range(len(REGIMES)):
            for j in range(2):
                c,h = make(i,j)
                path = Path(temp)/f'{i:02d}-{j}.npz'
                np.savez(path,**c)
                rows.append((path.with_suffix('.bin'),c,h))
        subprocess.run([sys.executable,'-I','-B',str(TESTS/'worker.py'),temp],
                       cwd='/workspace',check=True,timeout=540)
        results = []
        print('case',*AXES,'source_error regret')
        for path,c,h in rows:
            values,wrong,regret = score(path,c,h)
            print(path.stem,render(values),wrong, f'{regret:.9f}')
            results.append(np.r_[values,wrong,regret])
        matrix = np.array(results)
        means = matrix[:,:6].mean(axis=0)
        print('pool',render(means))
        print('max',render(matrix.max(axis=0)))
        print('pool_fail',*[k for k,b in zip(AXES,means>POOL) if b])
        worst = matrix.reshape(-1,2,8).max(1)
        fails = worst>np.r_[LIMIT,0,.41]
        for i,row in enumerate(fails):
            if row.any():
                print('regime_fail',i,*[k for k,b in zip(AXES+['source','regret'],row) if b])
        print('elapsed',round(time.monotonic()-start,3),
              'peak_rss_kib', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        check((means<=POOL).all() and not fails.any(), 'acceptance thresholds')


if __name__ == '__main__':
    main()
