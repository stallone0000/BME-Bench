"""Synchronize the two tables without touching trajectories or solutions."""
from pathlib import Path
import sys,re
d=Path(__file__).resolve().parents[2]/'tasks'/Path(__file__).resolve().parent.name
p=d/'tests/verify.py'
doc=d/'environment/CONTRACT.md'
v=p.read_text()
s=doc.read_text()
pool=sys.argv[1:6]
trial=sys.argv[6:]
assert len(trial)==len(pool)==5
for key,values in zip(('POOLED_CEILINGS','TRIAL_CEILINGS'),(pool,trial)):
 a=v.index(key+' = {')
 b=v.index('}',a)
 vals=iter(values)
 v=v[:a]+re.sub(r'": [0-9.]+,',lambda m:'": '+next(vals)+',',v[a:b])+v[b:]
rows=s.splitlines()
first=next(i for i,l in enumerate(rows) if l.startswith('| anatomical error'))
for i in range(5):
 rows[first+i]='|'.join(rows[first+i].split('|')[:3])+f'| {pool[i]} | {trial[i]} |'
p.write_text(v)
doc.write_text('\n'.join(rows)+'\n')
