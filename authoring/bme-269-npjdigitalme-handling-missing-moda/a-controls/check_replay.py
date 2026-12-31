"""Recheck raw replay vectors when a later change only affected ceilings."""
from pathlib import Path
import ast, re, hashlib, json
root=Path(__file__).resolve().parent
task=root.parents[2]/'tasks'/root.parent.name
def body(path):
    s=path.read_text()
    return s[:s.index('POOLED_LIMITS =')] + s[s.index('WALL_LIMIT_SEC ='):]
d=root/'pilots/cap/dev'
assert body(d/'verify.py') == body(task/'tests/verify.py')
for name in ('regimes.py','worker.py','test.sh'):
    assert (task/'tests'/name).read_bytes()==(d/name).read_bytes()
s=(task/'tests/verify.py').read_text()
limits={x.targets[0].id:ast.literal_eval(x.value) for x in ast.parse(s).body if isinstance(x,ast.Assign) and isinstance(x.value,ast.Dict)}
limits=dict(pooled=limits['POOLED_LIMITS'], **limits['REGIME_LIMITS'])
assert limits==json.loads((root/'caps.json').read_text())
raw=(root/'logs/preliminary.log').read_text()
assert hashlib.sha256((root/'r1_winner/survival.py').read_bytes()).hexdigest()+'  survival.py' in raw
data=json.loads(raw.split('BEGIN_RESULT\n')[1])
assert data['counts']=={'total':37,'pass':12,'fail':25}
scores=dict(pooled=data['pooled'],**data['regimes'])
for k,row in limits.items():
    assert all(scores[k][m]>v for m,v in row.items())
print("Full winner replay exceeds every current ceiling on identical center inputs")
print("All 25 numerical checks fail independently of resource checks")
