from pathlib import Path
import json, hashlib, ast, re
here=Path(__file__).resolve().parent
task=here.parents[2]/'tasks'/here.parent.name
for line in (here/'logs/round1/freeze.sha256').read_text().splitlines():
    expected,path=line.split()
    assert hashlib.sha256((here.parents[2]/path).read_bytes()).hexdigest()==expected
changes=json.loads((here/'validation_seeds.json').read_text())
for path in (task/'tests').iterdir():
    src=path.read_text()
    for k,v in changes.items():
        src=src.replace(k+'+',str(v)+'+')
    assert (here/'validation'/path.name).read_text()==src
print('PASS frozen source and independent RNG offsets only')
md=(task/'environment/CONTRACT.md').read_text()
py=ast.parse((task/'tests/run_verifier.py').read_text())
namespace={}
for node in py.body:
    if isinstance(node,ast.Assign) and node.targets[0].id in ('BATCH','ENGINE','SERIAL'):
        exec(compile(ast.Module(body=[node],type_ignores=[]),'limits','exec'),namespace)
pairs=[*namespace['BATCH'].values(), *namespace['ENGINE'], *namespace['SERIAL'].values()]
rows=[l for l in md.splitlines() if l.startswith('|') and re.search(r'0\.\d+',l)]
assert len(pairs)==len(rows)==11
for pair,row in zip(pairs,rows):
    assert list(pair)==[float(x) for x in re.findall(r'0\.\d+',row)],row
print('PASS 22 quality thresholds match public contract')
old=here.parents[2]/'easy-pool'/(here.parent.name+'__round-0')
for part in ['src','clt_infer']:
    for f in (old/'environment'/part).iterdir():
        if f.name!='__init__.py':
            assert f.read_bytes()==(task/f.relative_to(old)).read_bytes()
print('PASS original native and atlas starter code unchanged')
for line in (here/'r0_winner/files.sha256').read_text().splitlines():
    expected,path=line.split()
    assert hashlib.sha256((here/'r0_winner'/path).read_bytes()).hexdigest()==expected
print('PASS archived winner edited files')
