"""Replay the published decision on all measured regimes, bounding print precision."""
from pathlib import Path
import numpy as np
import re,ast,sys
grade=Path('/tests/grade.py').read_text()
for node in ast.parse(grade).body:
    if isinstance(node,ast.Assign) and node.targets[0].id in ('POOL','WORST'):
        exec(ast.unparse(node))
    if isinstance(node,ast.FunctionDef) and node.name=='main':
        decision=compile(ast.Expression(node.body[-1].value),'grade','eval')
for stem in sys.argv[1:]:
    s=Path('/proof',stem+'.log').read_text()
    result=[]
    for line in s.splitlines():
        fields=line.split()
        if len(fields)==7 and fields[0] not in ('peak','pooled'):
            try: result.append(list(map(float,fields[1:])))
            except ValueError: pass
    if len(result)==0 and 'NotImplementedError' in s:
        assert s.splitlines()[-2]=='0.0'
        print(stem,'integration rejection 0.0')
        continue
    assert len(result)==12
    for factor in [1-1e-8,1+1e-8]:
        mean,peak=np.mean(result,0)*factor,np.max(result,0)*factor
        reward=float(eval(decision))
        assert reward==float(s.splitlines()[-2]),(stem,reward)
    if reward:
        margins=100*(1-np.r_[np.mean(result,0)/POOL,np.max(result,0)/WORST])
        print(stem,reward, 'headroom',margins.min(),margins.max())
        assert margins.min()>=15 and margins.max()<=24
    else:
        print(stem, reward, 'pooled misses',sum(mean>POOL),'2+ axis misses',sum((np.array(result)>WORST).sum(1)>=2))
