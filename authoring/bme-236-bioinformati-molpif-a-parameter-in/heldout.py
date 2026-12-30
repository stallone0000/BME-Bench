import sys
import hashlib
from pathlib import Path
import subprocess
import numpy as np

SEEDS = (3146363944, 68870193, 1221873694)
PER_BATCH = 56
POOLED=np.array([.00621,.0485,.0382,.01515])
REGIME=np.array([.00875,.0625,.0458,.01875])

def prepare():
    # Isolate the reference imports from participant modules.
    src=Path('/workspace/core/models')
    dst=Path('core/models')
    dst.mkdir(parents=True)
    for name in ('bridge','common','model'):
        data=(src/(name+'.py')).read_bytes()
        if name=='model':
            data=data.partition(b'    def interdependency_modeling(')[0]
        if hashlib.sha256(data).hexdigest()!=CHECK[name]:
            raise ValueError('protected source changed: '+name)
        (dst/(name+'.py')).write_bytes(data)

def main():
    prepare()
    sys.path.insert(0,str(Path.cwd()))
    from fixtures import suite
    from exact import posterior
    from score import score
    root=Path.cwd()/'batch'
    root.mkdir()
    cases = [case for seed in SEEDS for case in suite(seed, PER_BATCH)]
    for i,c in enumerate(cases):
        np.savez(root/f'input{i:05}.npz',**c)
    subprocess.run([sys.executable,'-IB','/tests/worker.py',str(root)],
                   check=True,cwd='/workspace',timeout=500)
    values=[]
    for i,c in enumerate(cases):
        path=root/f'output{i:05}.npz'
        if path.stat().st_size>2**20:
            raise ValueError('oversize result')
        with np.load(path,allow_pickle=False) as z:
            values.append(score(c,dict(z),posterior(c)))
    groups = np.array(values).reshape(len(SEEDS), 12, PER_BATCH, 4).mean(axis=(0, 2))
    for i,row in enumerate(groups):
        print('group',i+1,*row.tolist())
    pooled=groups.mean(0)
    print('pooled',*pooled.tolist())
    print('worst',*groups.max(0).tolist())
    return np.all(pooled<=POOLED) and np.all(groups<=REGIME)

CHECK = {'model': '7d6f73b763aae4571eae4e8e849309bcd3d5690bec650d103603d64e82610e9a', 'bridge': 'e42783b137689392f36db634a9160de6de0ab6d51f336191e764b67ac72ff78e', 'common': 'f8ef903e5082a175c693d7f839ed69dce962965facd2574e0e9d77745c8a072c'}
if __name__=="__main__":
    sys.exit(0 if main() else 1)
