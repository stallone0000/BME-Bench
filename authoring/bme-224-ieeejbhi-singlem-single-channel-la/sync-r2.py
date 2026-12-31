"""Sync public table and private thresholds from a private limits file."""
from pathlib import Path
import json,hashlib,re,ast,math
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
p=t/'tests/workload.py'
lines=p.read_text().splitlines(True)
w=next(n for n in ast.parse(p.read_bytes()).body if isinstance(n,ast.Assign) and n.targets[0].id=='LIMITS')
lim=ast.literal_eval(w.value)
c=t/'environment/CONTRACT.md'
doc=c.read_text().splitlines(True)
indices=[i for i,l in enumerate(doc) if l.startswith('| ') and 'Scope' not in l]
assert len(indices)==len(lim)==7
values=json.loads((a/'limits-r2.json').read_text())
for i,key,v in zip(indices,lim,values,strict=True):
 assert len(v)==6
 lim[key]=dict(zip(lim[key],v))
 doc[i]='| '+doc[i].split('|')[1].strip()+' | '+' | '.join(f'{x:.5f}' for x in v)+' |\n'
for j in range(6):
 assert values[0][j]<math.sqrt(sum(v[j]**2 for v in values[1:])/6)
c.write_text(''.join(doc))
lines[w.lineno-1:w.end_lineno]=['LIMITS = {\n']+[f'    "{k}": {json.dumps(v)},\n' for k,v in lim.items()]+['}\n']
p.write_text(''.join(lines))
p=t/'tests/grade.py'
p.write_text(re.sub('("CONTRACT.md": ")[a-f0-9]{64}',lambda m:m[1]+hashlib.sha256(c.read_bytes()).hexdigest(),p.read_text()))
