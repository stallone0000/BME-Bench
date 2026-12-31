"""Independent recomputation in a process that never imports the submitted methods."""
import hashlib
import sys
import subprocess
import tempfile
import time
from pathlib import Path
import numpy as np

SEED = 2662235991
COUNT = 16
POOL = np.array([.42,1.15,.0266,.324,3.54])
WORST = np.array([.537,1.67,.0335,.373,4.62])
FROZEN = {
    'arm': 'ed6b87e231fd16573c5a5425d0fb6d7e65ff2b0edb62fb2e054b0cde21b10961',
    'geometry': '47567540b2728aabeb33aaf4dc80dc1f8be1df4fbf4d354108ac225df0db8e73',
    'costComputation': 'a7d2eca52940d28e6d93c43d250f77344429a7318aae744d8e4292e33957618b',
    'solverSimulator': '2f727777c5170bd88b500df53346ea79b32a7e0093b049263ccfc7f66bbb0ee3'
}
MARK = b'    # Begin editable section\n'

CHILD = """
import sys, numpy as np
sys.path.insert(0,'.')
from solverSimulator import Replay
with np.load('inputs.npz',allow_pickle=False) as data:
    arrays = dict(data)
with open('q.bin','wb') as f:
    for i in range(len(arrays['tool'])):
        obs = {key:a[i].copy() for key,a in arrays.items()}
        q = np.asarray(Replay().stepSimulator(obs))
        if q.shape != (len(obs['tool']),6) or q.dtype.kind not in 'fiu':
            raise ValueError('expected a real N by 6 matrix')
        np.asarray(q,dtype='<f8').tofile(f)
"""

def check(root):
    public = root/'engine'
    public.mkdir()
    for module, expected in FROZEN.items():
        name = module+'.py'
        file = Path('/workspace')/name
        data = file.read_bytes()
        prefix,mark,_ = data.partition(MARK)
        if hashlib.sha256(prefix+mark).hexdigest() != expected:
            raise ValueError('changed fixed code in '+name)
        (public/name).write_bytes(prefix+mark)
        (root/name).write_bytes(data)
    sys.path[:0] = [str(public),str(Path(__file__).resolve().parent)]
    from phantom import scene
    from score import evaluate
    scenes = [scene(k,j,SEED) for k in range(13) for j in range(COUNT)]
    np.savez(root/'inputs.npz',**{key:np.stack([s[0][key] for s in scenes]) for key in scenes[0][0]})
    subprocess.run([sys.executable,'-I','-B','-c',CHILD],cwd=root,check=True)
    output = root/'q.bin'
    if output.stat().st_size != len(scenes)*112*6*8:
        raise ValueError('wrong output size')
    paths = np.fromfile(output,dtype='<f8').reshape(len(scenes),112,6)
    scores = []
    guards = {}
    for q,s in zip(paths,scenes):
        metrics,checks = evaluate(q,*s)
        scores.append(metrics)
        for key,value in checks.items():
            guards[key] = max(guards.get(key,-np.inf),float(value))
    stats = np.array(scores).reshape(13,COUNT,5)
    powers = [1.,.5,.5,.5,1.]
    by = stats.mean(1)**powers
    pooled = stats.mean((0,1))**powers
    for i,row in enumerate(by):
        print('group',i+1,*row)
    print('pooled',*pooled)
    print('worst',*by.max(0))
    print('guards',guards)
    return (np.all(np.isfinite(by)) and np.all(pooled<=POOL) and np.all(by<=WORST)
            and max(guards.values())<=1e-8)

if __name__ == '__main__':
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        passed = check(Path(folder))
    print('elapsed',time.monotonic()-start)
    sys.exit(0 if passed else 1)
