from pathlib import Path
import re,sys
a=Path.cwd()
t=a.parents[1]/'tasks'/a.name
pool=[.0239,.00795,.0289,.01006,.0115,float(sys.argv[1])]
local=[.031,.0098,.0365,.0144,.01428,float(sys.argv[2])]
keys='short archive change system missing motion'.split()
p=t/'tests/grade.py'
s=re.sub('limits = dict.*','limits = dict('+','.join(f'{key}={v}' for key,v in zip(keys,pool))+')',p.read_text())
s=re.sub('individual = .*','individual = '+repr(local),s)
p.write_text(s)
p=t/'environment/CONTRACT.md'
s=p.read_text().replace('RMS of submitted minus actual power over K windows','RMS of sqrt(submitted power) − sqrt(actual power) over K windows, in normalized artifact amplitude')
for key,x,y in zip(keys,pool,local):
 if key in ("short","change"): y=f"{y} × F"
 s=re.sub(r'(\| '+key.title()+r' \| [^|]+\|).*',rf'\g<1> {x} | {y} |',s)
p.write_text(s)
for d,seed in [('holdout','7924187+index*307'),('unseen','614923+index*419'),('blind','2359061+index*809')]:
 import shutil
 dst=a/'revision'/d
 shutil.copytree(t/'tests',dst,dirs_exist_ok=True)
 q=dst/'series.py'
 q.write_text(q.read_text().replace('348125+index*167',seed))
