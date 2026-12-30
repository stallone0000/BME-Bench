"""Recompute all 54 scores per completed run from the individual plate receipts."""
import ast
import hashlib
import json
import math
import re
import sys
from pathlib import Path

A = Path(__file__).resolve().parent
T = A.parents[1]/'tasks'/A.name
L = A/'logs-r1'
names = ['Cell','Mean','Local','Dose','Flux','Detector']
labels = ['Balanced','Broad blur','Dose overlap','Low depth','Sensitive slow','Resistant fast','Steep','High residue','Pool']
contract = (T/'environment/CONTRACT.md').read_text()
caps = [[float(v) for v in line.split('|')[2:-1]] for line in contract.splitlines() if line.startswith('|') and line.split('|')[1] in labels]
assert len(caps)==9
ver = ast.parse((T/'tests/verify.py').read_text())
defs = {n.targets[0].id:ast.literal_eval(n.value.args[0]) for n in ver.body if isinstance(n,ast.Assign) and n.targets[0].id in ('POOL','MAX')}
assert defs['MAX']+[defs['POOL']]==caps

def read(key):
    txt = (L/(key+'.log')).read_text()
    reward = float(re.search(r'^reward (.*)$',txt,re.M)[1])
    ms = int(re.search(r'^elapsed_ms (.*)$',txt,re.M)[1])
    mib = int(re.search(r'^bytes_peak (.*)$',txt,re.M)[1])/2**20
    plates = [(int(r),int(i),json.loads(v)) for r,i,v in re.findall(r'^plate (\d+) (\d+) metrics (\[.*?\])',txt,re.M)]
    if key=='r0_winner':
        assert reward==0 and "prior violations {'reservoir': 5, 'irreversible': 4}" in txt
        assert all(v/3>c for v,c in zip(plates[0][2],caps[0]))
        return dict(reward=reward,ms=ms,mib=mib)
    meta = json.loads(next(l for l in txt.splitlines() if l.startswith('{')))
    assert [(r,i) for r,i,_ in plates]==[divmod(j,8) for j in range(24)]
    assert not meta['invalid_epochs']
    rows = meta['regimes'] + [meta['pool']]
    expected = [[sum(v[k] for r,i,v in plates if i==j)/3 for k in range(6)] for j in range(8)]
    expected.append([math.sqrt(sum(v[k]**2 for v in expected)/8) for k in range(6)])
    assert max(abs(x-y) for row,e in zip(rows,expected) for x,y in zip(row,e))<1e-14
    margin = [[100*(1-x/c) for x,c in zip(row,lim)] for row,lim in zip(rows,caps)]
    misses = [[k for k,x in zip(names,m) if x<0] for m in margin]
    assert [len(m) for m in misses[:-1]] == meta['failed']
    assert reward==float(not any(misses))
    assert meta['peak_mib']<=3072 and mib<=3072
    return dict(reward=reward,ms=ms,mib=mib,rows=rows,margin=margin,misses=misses,seed=meta['root'],seconds=meta['seconds'])

if __name__=='__main__':
    for key in sys.argv[1:]:
        r = read(key)
        print(key,r['reward'],r['ms'])
        for lab,m in zip(labels,r.get('margin',[])):
            print(lab,*[round(x,2) for x in m])
