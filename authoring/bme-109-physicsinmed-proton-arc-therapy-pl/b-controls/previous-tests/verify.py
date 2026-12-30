import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types
import numpy as np

sys.path.insert(0,'/tests')
from phantom import make, FAMILIES
from audit import replay, require

root = Path('/workspace')
# Trusted immutable portion of the delivered module.
prefix = (root/'trajectory.py').read_bytes().split(b'# Extension point')[0]
require(hashlib.sha256(prefix).hexdigest()=='4c5edebfcb7624db872f312bda9476809cbe494b6409380533b626ba1bad7cee','changed motion library')
engine = types.ModuleType('motion')
exec(compile(prefix,'motion','exec'),engine.__dict__)
scores = []
passed = True
start = time.monotonic()
for i in range(len(FAMILIES)):
    c = make(i)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        np.savez(d/'fields.npz',wet=c['wet'], obstruction=c['obstruction'])
        meta = {k:v for k,v in c.items() if k not in ('wet','obstruction')}
        (d/'case.json').write_text(json.dumps(meta,default=lambda a:a.tolist()))
        subprocess.run(['python3','-IB','-c',"""
import sys,json,numpy as np
from pathlib import Path
sys.path.insert(0,'/workspace')
import trajectory
base=Path(sys.argv[1])
c=json.loads((base/'case.json').read_text())
c.update(dict(np.load(base/'fields.npz',allow_pickle=False)))
c['windows']=[[(a,np.array(r)) for a,r in w] for w in c['windows']]
c['spots']=np.array(c['spots'])
c['mu']=np.array(c['mu'])
(base/'plan.json').write_text(json.dumps(trajectory.plan(c),allow_nan=False))
""",tmp],cwd=root,check=True)
        path = d/'plan.json'
        require(path.stat().st_size<=32768,'oversized')
        raw,minimum,total = replay(engine,c,json.loads(path.read_text()))
    ratios = raw/np.array(c['limits'])
    scores.append(ratios)
    ok = (ratios<=1).all() and minimum>=c['floor']
    passed &= bool(ok)
    print(json.dumps(dict(case=i,raw=raw.tolist(),min=minimum,time=total,
                          ratios=ratios.tolist(),ok=bool(ok))),flush=True)
pooled = np.mean(scores,axis=0)
passed &= bool((pooled<=.97).all())
print('pooled',pooled,'passed',passed,'elapsed',time.monotonic()-start)
if passed:
    Path('/logs/verifier/reward.txt').write_text('1.0\n')
