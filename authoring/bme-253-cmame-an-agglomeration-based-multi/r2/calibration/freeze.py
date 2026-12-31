from pathlib import Path
import re
a=Path(__file__).resolve().parent.parent
t=a.parents[1]/'tasks'/a.name
c=t/'environment/CONTRACT.md'
v=t/'tests/verify.py'
cap={
"Core":(.02195,.02485),
"Spill":(.00224,.00272),
"Loss":(.00397,.00478),
"Shadow":(.00310,.00376),
"Late":(.00395,.00502),
"Quiet":(.00158,.001815)}
s=v.read_text()
d=c.read_text()
for k,(p,w) in cap.items():
    vals=iter([w,p])
    s=re.sub('    "'+k+'": [0-9.]+,',lambda m:'    "'+k+'": '+str(next(vals))+',',s)
    d=re.sub(r'^\| '+k+r' \| .*$',f'| {k} | {p} | {w} |',d,flags=re.M)
c.write_text(d)
v.write_text(s)
