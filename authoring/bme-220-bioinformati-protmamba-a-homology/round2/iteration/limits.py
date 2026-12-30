from pathlib import Path
import re
a=Path(__file__).resolve().parents[2]
t=a.parents[2]/'tasks'/a.name
keys='Switch Preview Full Shared Moved Handoff'.split()
vals='0.00216 0.00239 1.26e-7 1.29e-7 1.26e-7 1.29e-7 0.0607 0.0686 0.0658 0.0722 0.0460 0.0479'.split()
p=t/'environment/CONTRACT.md'
s=p.read_text()
for i,v in enumerate(vals):s=s.replace('@'+hex(i+1)[2:],v)
p.write_text(s)
p=t/'tests/verify_b.py'
s=p.read_text()
for j,k in enumerate(['SUITE','FAMILY']):
    i=s.index(k+'_CEILINGS = {')
    s=s[:i]+k+'_CEILINGS = {\n'+''.join(f'    "{name}": {x},\n' for name,x in zip(keys,vals[j::2]))+s[s.index('}',i):]
p.write_text(s)
