"""Apply stricter upper bounds consistently to published and internal tables."""
from pathlib import Path
import ast
import json

a=Path(__file__).resolve().parent
task=a.parents[1]/'tasks'/a.name
original=(a/'repair-results/pilot/hidden_suite.py').read_text()
caps=ast.literal_eval(original.split('CAPS = ')[1].split('\n\n')[0])
def metrics(run):
    m=json.loads((a/'repair-results'/'calibration'/run/'results.json').read_text())['metrics']
    return dict(m['regimes'],Pooled=m['pooled'])
dev,reg=map(metrics,('dev','fresh'))
rows=[]
lines=[]
for group,bounds in caps.items():
    values=[]
    for key,cap in bounds.items():
        high=max(dev[group][key],reg[group][key])
        low=min(dev[group][key],reg[group][key])
        # Keep every binding threshold. Reduce slack only where both
        # calibration suites have room for a stricter target.
        digits=2 if key=='doublet' else 3
        limit=min(cap,round((high+low)/2/.79,digits))
        print(group,key,cap,limit,round(100*(1-high/limit),2),round(100*(1-low/limit),2))
        values.append(f'{limit:.{digits}f}')
    rows.append('| '+' | '.join([group]+values)+' |')
    items=', '.join(f'"{k}": {v}' for k,v in zip(bounds,values))
    lines.append(f'    "{group}":'.ljust(19)+'{'+items+'},')
new=original.split('CAPS = ')[0]+'CAPS = {\n'+'\n'.join(lines)+'\n}\n\n'+original.split('CAPS = ')[1].split('\n\n',1)[1]
spec=(a/'repair-results/pilot/CONTRACT.md').read_text()
spec=spec.split('| Skew |')[0]+'\n'.join(rows)+'\n\nReward is'+spec.split('Reward is')[1]
if __name__=='__main__' and '--write' in __import__('sys').argv:
    (task/'tests/hidden_suite.py').write_text(new)
    (task/'environment/CONTRACT.md').write_text(spec)
