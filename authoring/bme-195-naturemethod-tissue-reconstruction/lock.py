from pathlib import Path
from hashlib import sha256
a=Path(__file__).parent
t=a.parents[1]/'tasks'/a.name
p=t/'tests/limits.py'
s=p.read_text().split('LOCKED =')[0] if p.exists() else 'POOLED = [1]*5\nWORST = [1]*5\n'
for group, names in [('LOCKED',['__init__','engine','sampling']),('STARTER',['model','self_attention'])]:
 d={'models/'+k+'.py':sha256((t/'environment/models'/(k+'.py')).read_bytes()).hexdigest() for k in names}
 s+=group+' = '+repr(d)+'\n'
p.write_text(s)
