from pathlib import Path
root=Path(__file__).resolve().parent
task=root.parents[1]/'tasks'/root.name
limits=[('0.501','0.740'),('1.314','1.67'),('0.061','0.1051'),('0.361','0.596'),('0.00318','0.00441'),('0.511','0.635')]
p=task/'environment/CONTRACT.md'
import re
it=iter(limits)
p.write_text(re.sub(r'(?m)^(\| [^|]+ \| )\d.*$',lambda m:m[1]+' | '.join(next(it))+' |',p.read_text()))
p=task/'tests/metrics.py'
s=p.read_text()
for k,x in zip(('POOL','LIMIT'),zip(*limits)):
 s=re.sub('(?m)^'+k+' = .*$',k+' = np.array(['+', '.join(x)+'])',s)
p.write_text(s)
