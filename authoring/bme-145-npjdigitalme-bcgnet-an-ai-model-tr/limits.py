from pathlib import Path
import re,sys
task=Path.cwd().parents[1]/'tasks'/Path.cwd().name
p=task/'tests/verify.py'
c=task/'environment/CONTRACT.md'
lines=c.read_text().splitlines()
for i,(pool,w) in enumerate(zip(sys.argv[1:7],sys.argv[7:13])):
    lines[i-6]=lines[i-6].split('|')[0]+'|'+lines[i-6].split('|')[1]+'| '+pool+' | '+w+' |'
c.write_text('\n'.join(lines)+'\n')
s=p.read_text()
for k,vals in [('POOL',sys.argv[1:7]),('WORST',sys.argv[7:13])]:
    s=re.sub('^'+k+' = .*',k+' = np.array(['+', '.join(vals)+'])',s,flags=re.M)
p.write_text(s)
