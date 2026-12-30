from pathlib import Path
import re
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
pools=[.172,.231,.518,.512,.343]
cells=[.256,.291,.640,.628,.439]
c=t/'environment/CONTRACT.md'
lines=c.read_text().splitlines()
i=0
for j,line in enumerate(lines):
 if re.search(r'\| 0\.\d+ \| 0\.\d+ \|$',line):
  lines[j]=line.rsplit(' | ',2)[0]+f' | {pools[i]:.3f} | {cells[i]:.3f} |'
  i+=1
assert i==5
c.write_text('\n'.join(lines)+'\n')
p=t/'tests/grade.R'
s=p.read_text()
q=a/'report.py'
r=q.read_text()
for label,arr in [('pool',pools),('cell',cells)]:
 s=re.sub('^'+label+'_limit .*$',label+'_limit <- c('+','.join(map(str,arr))+')',s,flags=re.M)
 r=re.sub('^'+label+'=.*$',label+'='+str(arr),r,flags=re.M)
tmp = a/"next.R"
tmp.write_text(s)
tmp.replace(p)
q.write_text(r)
