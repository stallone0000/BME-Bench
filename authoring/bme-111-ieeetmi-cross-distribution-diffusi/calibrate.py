from pathlib import Path
import re
t=Path('../../tasks')/Path.cwd().name
g=t/'tests/grade.py'
doc=t/'environment/CONTRACT.md'
s=g.read_text()
d=doc.read_text().splitlines()
names=['Attenuation','Edge','Section change','Drift','Stripe','Projection']
raw=Path('oraclecal.log').read_text()
for key,row,col in [('POOL','mean',-3),('CAP','max',-2)]:
    values=[float(v) for v in re.search('^'+row+' (.*)',raw,re.M)[1].split()]
    limits=[format(v*1.218,'.3g') for v in values]
    print(key,limits)
    s=re.sub('^'+key+' = .*',key+' = np.array(['+', '.join(limits)+'])',s,flags=re.M)
    for i,name in enumerate(names):
        loc=next(j for j,x in enumerate(d) if x.startswith('| '+name+' |'))
        cells=d[loc].split('|')
        cells[col]=' '+limits[i]+' '
        d[loc]='|'.join(cells)
g.write_text(s)
doc.write_text('\n'.join(d)+'\n')
