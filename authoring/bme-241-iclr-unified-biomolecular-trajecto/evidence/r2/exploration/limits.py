from pathlib import Path
import sys,re
a=Path(__file__).resolve().parent
task=a.parents[1]/'tasks'/a.name
p=task/'tests/verify_hidden.py'
s=p.read_text()
c=task/'environment/CONTRACT.md'
doc=c.read_text()
vals=sys.argv[1:]
assert len(vals)==10
for i,key in enumerate(('POOLED_CEILINGS','REGIME_CEILINGS')):
 start=s.index(key+' = {')
 end=s.index('}',start)
 numbers=iter(vals[5*i:5*i+5])
 s=s[:start]+re.sub(r': 0\.\d+,',lambda _: ': '+next(numbers)+',',s[start:end])+s[end:]
lines=doc.splitlines()
index=0
for j,row in enumerate(lines):
 if row.startswith('| ') and ' | 0.' in row:
    lines[j]='|'.join(row.split('|')[:3])+'| '+vals[index]+' | '+vals[index+5]+' |'
    index+=1
assert index==5
c.write_text('\n'.join(lines)+'\n')
p.write_text(s)
