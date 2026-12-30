"""Set named limits in both public contract and machine checks."""
import sys,ast,json
from pathlib import Path
import re
here=Path(__file__).resolve().parent
task=here.parents[2]/'tasks'/here.parent.name
v=task/'tests/verify_suite.py'
p=task/'environment/CONTRACT.md'
suite=v.read_text()
doc=p.read_text()
limits=json.loads((here/'limits.json').read_text())
for key,(pooled,ceiling) in limits.items():
    pattern=r'\| `'+key+r'` \| [0-9.]+ \| [0-9.]+ \|'
    doc,n=re.subn(pattern,f'| `{key}` | {pooled} | {ceiling} |',doc)
    assert n==1
    for name,val in [('POOLED_THRESHOLDS',pooled),('WORST_CASE_CEILINGS',ceiling)]:
        pattern=r'('+name+r' = \{[^}]*?"'+key+r'": )[0-9.]+,'
        suite,n=re.subn(pattern,lambda m:m[1]+str(val)+',',suite)
        assert n==1
ast.parse(suite)
v.write_text(suite)
p.write_text(doc)
