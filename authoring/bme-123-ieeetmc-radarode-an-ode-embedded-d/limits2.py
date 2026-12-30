from pathlib import Path
import sys,re
t=Path(sys.argv[1])
pooled=[.79,1.10,.975,.0116,.00238]
local=[.94,1.30,1.13,.015,.00285]
p=t/'tests/evaluate.py'
s=p.read_text()
for name,row in [('local',local),('pooled',pooled)]:
    s=re.sub('^'+name+'=.*',name+'='+repr(row),s,flags=re.M)
p.write_text(s)
p=t/'environment/CONTRACT.md'
lines=p.read_text().splitlines()
it=iter(zip(pooled,local))
for i,l in enumerate(lines):
    if l.startswith('| ') and 'mean(' in l:
        left,right=next(it)
        lines[i]=l.rsplit('|',3)[0]+f'| {left} | {right} |'
p.write_text('\n'.join(lines)+'\n')
