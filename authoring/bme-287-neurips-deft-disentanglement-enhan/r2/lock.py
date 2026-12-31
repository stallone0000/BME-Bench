"""Apply common scoring constants to both grader and contract."""
from pathlib import Path
import json
a=Path(__file__).resolve().parents[1]
task=a.parents[1]/'tasks'/a.name
names=('suppression','subject','change','lateralization','reconstruction','quiet')
scores=json.loads((a/'r2/limits.json').read_text())
contract=task/'environment/CONTRACT.md'
s=contract.read_text()
rows=['| '+regime.capitalize()+' | '+' | '.join(f'{v:.4f}' for v in row)+' |' for regime,row in scores.items()]
contract.write_text(s[:s.index('| Pooled |')]+'\n'.join(rows)+s[s.index('\n\nThere is no rounding'):])
grader=task/'tests/grader.py'
s=grader.read_text()
limits={key:dict(zip(names,row,strict=True)) for key,row in scores.items()}
grader.write_text(s[:s.index(' = {',s.index('CEILINGS:'))]+' = '+json.dumps(limits,indent=4)+s[s.index('\n\nSTARTUP_LIMIT_SEC'):])
for name in ['development','calibration3','calibration4','initial-lock/validation','second-lock/validation','third-lock/validation']:
    d=json.loads((a/'results/r2'/name/'results.json').read_text())
    for key,group in limits.items():
        margin=[]
        for axis,limit in group.items():
            m=next(c['metrics'] for c in d['cases'] if c['name']==key+'_'+axis)
            score=m.get('worst',m.get('pooled'))
            margin.append(round(100*(1-score/limit),2))
        print(name,key,margin)
