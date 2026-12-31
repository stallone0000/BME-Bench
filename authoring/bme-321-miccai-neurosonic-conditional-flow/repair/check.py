"""Audit hashes, archive metadata, verifier identity and contract parity."""
import ast
import hashlib
import json
import re
from pathlib import Path
import zipfile

here=Path(__file__).resolve().parent
a=here.parent
task=a.parents[1]/'tasks'/a.name
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

for path in [here/'locked.sha256',here/'frozen.sha256']:
    for line in path.read_text().splitlines():
        sha,f=line.split('  ',1)
        p=Path(f)
        if path.name=='frozen.sha256' and p.name=='metrics.py':
            p=here/'original_metrics.py'
        assert digest(p)==sha
def constants(file):
    node=ast.parse(file.read_text())
    result={}
    for stmt in node.body:
        if isinstance(stmt,ast.Assign):
            key=stmt.targets[0].id
            if key in ('MEAN_CEILINGS','INDIV_CEILINGS'):
                result[key]=ast.literal_eval(stmt.value)
                stmt.value=ast.Constant(None)
    return result, ast.dump(node)
old,code=constants(here/'original_metrics.py')
new,actual=constants(task/'tests/metrics.py')
assert code==actual
rows=re.findall(r'\| (0\.\d+) \| (0\.\d+) \|', (task/'environment/CONTRACT.md').read_text())
assert len(rows)==5
for i,key in enumerate(['MEAN_CEILINGS','INDIV_CEILINGS']):
    assert [float(row[i]) for row in rows]==list(new[key].values())
    assert all(0 < limit < old[key][axis] for axis, limit in new[key].items())
public={p.relative_to(task).as_posix():digest(p) for p in task.rglob('*') if p.is_file() and (task/'environment' in p.parents or p.parent==task)}
listed={name:h for h,name in re.findall(r'^([a-f0-9]{64})  (.+)$',(a/'PUBLIC-HANDOFF.md').read_text(),re.M)}
assert listed==public
assert (task/'environment/LICENSE').read_bytes()==(a/'upstream-repo/LICENSE').read_bytes()
with zipfile.ZipFile(task/'environment/bank.npz') as z:
    assert all(x.date_time==(1980,1,1,0,0,0) and not x.comment for x in z.infolist()) and not z.comment
    print('archive members',len(z.infolist()))
print('public hashes',len(public),'source integrity, license, contract and ceiling parity OK')
