from pathlib import Path
import re
pool=[.0665,.064,.115,.091,.02555]
cap=[.0796,.071,.133,.107,.0278]
p=Path('tests/grade.py')
s=p.read_text()
for k,v in zip(['POOL','CAP'],[pool,cap]):
    s=re.sub('^'+k+' = .*',k+' = np.array('+str(v)+')',s,flags=re.M)
p.write_text(s)
p=Path('environment/CONTRACT.md')
s=p.read_text().splitlines()
idx=0
for i,l in enumerate(s):
    if l.startswith('| ') and l.endswith(' |') and not l.startswith('| Score'):
        s[i]=l.rsplit(' | ',2)[0]+f' | {pool[idx]} | {cap[idx]} |'
        idx+=1
assert idx==5
p.write_text('\n'.join(s)+'\n')
