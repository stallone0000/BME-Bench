import ast
import sys
import subprocess
import time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
from phantom import case, REGIMES
sys.path.insert(0,'/opt/reference')
from pipeline import features, Recording, render, check

torch.set_num_threads(1)
POOL = np.array([.0650,.0410,.0748,.0450,.1040,.0760])
CAP = np.array([.1012,.0520,.0910,.0650,.1750,.0865])
COUNT = 16


def integration():
    for path, cls, hook in [('util/dataset.py','Recording','recover'),('models/ast_ftms.py','FrequencyTransfer','estimate')]:
        def methods(base):
            module = ast.parse(Path(base,path).read_text())
            obj, = [v for v in module.body if isinstance(v,ast.ClassDef) and v.name == cls]
            return {v.name:ast.dump(v) for v in obj.body if isinstance(v,ast.FunctionDef)}
        original, new = methods('/opt/reference'), methods('/workspace')
        for key in original:
            if (original[key] == new[key]) == (key == hook):
                raise ValueError('check required method edits and fixed methods')
    for path in ['util/utils.py','pipeline.py','util/__init__.py','models/__init__.py']:
        if Path('/opt/reference',path).read_bytes() != Path('/workspace',path).read_bytes():
            raise ValueError('fixed file changed')


def evaluate(proc, seed):
    all_scores = []
    gains = []
    for i in range(len(REGIMES)):
        totals = np.zeros((2,6))
        for j in range(COUNT):
            phone, scope, truth, masks = case(np.random.default_rng([seed,i,j]), i,j)
            proc.stdin.write(phone.tobytes()+scope.tobytes())
            proc.stdin.flush()
            clean, background = Recording().align(truth)
            source = features(scope)
            target = features(background)
            ideal = render(source,target).astype(float)
            res = np.frombuffer(proc.stdout.read(12256*8),'<f8')
            wave = check(res[:12000],(12000,),-1,1)
            mu = check(res[12000:12128],(128,),-20,30)
            sigma = check(res[12128:],(128,),.00099,20)
            actual = render(source,features(wave),(mu,sigma)).astype(float)
            # Active acoustic bands
            diff = (actual-ideal)[:,2:45]
            dc = diff.mean(0)
            e = wave - clean
            gains.append(np.linalg.norm(wave)/np.linalg.norm(clean.astype(float)))
            power = masks @ (clean.astype(float)**2)
            active = power > 0
            totals[0,:4] += np.sqrt((masks @ (e*e))/np.where(active,power,1))
            totals[1,:4] += active
            totals[0,4:] += np.sqrt([(dc**2).mean(), ((diff-dc)**2).mean()])
            totals[1,4:] += 1
        row = totals[0]/totals[1]
        all_scores.append(totals)
        print(i, *[f'{x:.7f}' for x in row], flush=True)
    a = np.array(all_scores)
    worst = (a[:,0]/a[:,1]).max(0)
    pooled = a[:,0].sum(0)/a[:,1].sum(0)
    print('pool', *[f'{x:.8f}' for x in pooled])
    print('peak', *[f'{x:.8f}' for x in worst])
    print("gain",min(gains),max(gains))
    return min(gains)>=.7 and max(gains)<=1.3 and (pooled<=POOL).all() and (worst<=CAP).all()


if __name__ == '__main__':
    start = time.monotonic()
    integration()
    p = subprocess.Popen([sys.executable,'-B','-u','-c', Path(__file__).with_name('run.py').read_text()],
                         cwd='/workspace', stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        ok = evaluate(p,3150988298)
    finally:
        p.stdin.close()
        p.terminate()
        p.wait()
    print('seconds',round(time.monotonic()-start,2))
    sys.exit(0 if ok else 1)
