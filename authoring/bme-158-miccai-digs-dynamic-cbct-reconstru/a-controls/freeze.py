"""One source of truth for the six pairs of acceptance limits."""
from pathlib import Path
import re,json,hashlib,sys
w=Path(__file__).resolve().parent
task=w.parents[2]/'tasks'/w.parent.name
limits=json.loads((w/'limits.json').read_text())
contract=task/'environment/CONTRACT.md'
verifier=task/'tests/run_verifier.py'
s=contract.read_text()
v=verifier.read_text()
assert len(limits)==6
for key,(mean,worst) in limits.items():
    assert 0<mean<worst
    s,n=re.subn(r'(?m)^\| `'+key+r'` \|.*$',f'| `{key}` | {mean} | {worst} |',s)
    assert n==1
    for block,value in [('MEAN', mean), ('SCAN', worst)]:
        v,n=re.subn(r'(LIMITS_'+block+r' = \{[^}]*?"'+key+r'": )[^,]+,',lambda m:m[1]+str(value)+',',v)
        assert n==1
contract.write_text(s)
verifier.write_text(v)
