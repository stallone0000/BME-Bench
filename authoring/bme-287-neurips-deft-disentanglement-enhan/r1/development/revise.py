from pathlib import Path
import sys, json
import numpy as np
a=Path(__file__).resolve().parent.parent.parent
root=a/'results/r1'
t=a.parents[1]/'tasks'/a.name
scores=[]
for p in [root/'design'/str(i)/'results.json' for i in (391853,653712,874183)]+[root/'preliminary/fresh/62048371/results.json']:
    d=json.loads(p.read_text())
    scores.append([[v['value'] for v in group.values()] for group in d['metrics'].values()])
x=np.array(scores)
cap=x.mean(0)/.805
low=x.max(0)/.848
high=x.min(0)/.762
cap=np.round(np.clip(cap,low,np.maximum(high,low)),4)
for c in cap: print(c)
for row in 100*(1-x/cap):print(np.round(row,1))
if 'write' in sys.argv:
    groups=list(d['metrics'])
    f=t/'tests/verify_b.py'
    s=(a/'r1/firstverify.py').read_text()
    f.write_text(s[:s.index('LIMITS =')]+'LIMITS = {\n'+''.join(f'    "{k}": {v.tolist()},\n' for k,v in zip(groups,cap))+'}\n'+s[s.index("MAX_RUNTIME_SEC ="):])
    s=(a/'r1/firstcontract.md').read_text()
    table=''
    for g,v in zip(groups,cap):
        table+='| '+g.title()+' | '+' | '.join(f'{x:.4f}' for x in v)+' |\n'
    (t/'environment/CONTRACT.md').write_text(s[:s.index('| Pooled |')]+table+s[s.index('\nThere is no rounding'):])
