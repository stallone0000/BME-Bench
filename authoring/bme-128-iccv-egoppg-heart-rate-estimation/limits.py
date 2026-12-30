from pathlib import Path
import re
task=Path('../../tasks')/Path.cwd().name
local=[.111,.146,.025,.19,.274]
pooled=[.080,.100,.01615,.114,.164]
p=task/'tests/grade.py'
s=p.read_text()
for name,values in [('local',local),('pooled',pooled)]:
 s=re.sub('^'+name+' = .*',name+' = np.array('+str(values)+')',s,flags=re.M)
p.write_text(s)
p=task/'environment/CONTRACT.md'
s=p.read_text()
for name,x,y in zip('Wave Burst Motion Rate Change'.split(),pooled,local):
 s=re.sub(r'^(\| '+name+r' \|.*? \|) [0-9.]+ \| [0-9.]+ \|',rf'\g<1> {x} | {y} |',s,flags=re.M)
p.write_text(s)
