"""Fit ceilings only to two calibration cohorts, prior to any held-out runs."""
from pathlib import Path
import json,re
base=Path(__file__).resolve().parent
task=base.parents[2]/'tasks'/base.parent.name
a,b=[json.loads((base/f'{f}.json').read_text())['metrics'] for f in ('cal6000','fresh_cal6000')]
contract=task/'environment/CONTRACT.md'
grade=task/'tests/grade.py'
s=contract.read_text()
g=grade.read_text()
for scope,metrics in a.items():
 vals=[(v+b[scope][m])/(2*.805) for m,v in metrics.items()]
 row=[f'{x:.4f}' for x in vals]
 label=scope.split('_')[-1].capitalize()
 s,n=re.subn(r'(?m)^\| '+label+r' \|.*$','| '+label+' | '+' | '.join(row)+' |',s)
 assert n==1
 g,n=re.subn(r'(?m)^    "'+scope+r'": .*$',f'    "{scope}": ['+', '.join(row)+'],',g)
 assert n==1
 print(scope,*row)
contract.write_text(s)
grade.write_text(g)
