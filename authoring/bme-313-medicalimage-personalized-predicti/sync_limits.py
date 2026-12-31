"""Mirror the numeric contract table into the independent grader at authoring time."""
from pathlib import Path
import ast
import re
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
metrics=['spread_balance','origin','early_density','visibility','infiltration']
rows=[row.split('|') for row in (t/'environment/CONTRACT.md').read_text().splitlines() if row.startswith('| ') and row.split('|')[1].strip().lower().replace(' ','_') in metrics]
assert [row[1].strip().lower().replace(' ','_') for row in rows]==metrics
path=t/'tests/grade.py'
source=path.read_text()
for name,idx in [('POOLED_CEILINGS',-3),('GROUP_CEILINGS',-2)]:
    table={k:float(row[idx]) for k,row in zip(metrics,rows)}
    replacement=name+' = {\n'+''.join(f'    "{key}": {value},\n' for key,value in table.items())+'}'
    source,n=re.subn(name+r' = \{[^}]+\}',replacement,source)
    assert n==1
    ast.parse(source)
if source!=path.read_text():
    tmp=path.with_suffix('.new')
    tmp.write_text(source)
    tmp.replace(path)
