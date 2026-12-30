from pathlib import Path
a=Path.cwd()
t=a.parents[1]/'tasks'/a.name
s=(a/'revision/original/series.py').read_text()
s=s.replace('927541','348125').replace('    motion = (ms*outer[0]).repeat(k,1,1)','''    profile = normal(16)
    profile /= profile.square().mean().sqrt()
    motion = (ms*profile[:,None]*profile).repeat(k,1,1)''').replace('    power = .5+.29*(1.4*phase+index).cos()+.38*(rand(k)-.5)','''    # Residual motion intervals after censoring
    center = 1+rand(1)*(k-3)
    distance = (t.arange(k)-center).abs()
    power = .012+.036*rand(k)+(.53+.37*rand(1))*(-.5*(distance/(1.+.3*(index%4)))**2).exp()''')
import re
lines=s.splitlines()
for i in range(12):
 j=next(j for j,r in enumerate(lines) if r.startswith(" ('"))+i
 row=lines[j].split(',')
 row[1]=str(20+i%5)
 row[7]=str([.05,.11,.06,.07,.04,.08,.05,.06,.08,.07,.06,.09][i])
 row[10]=str([2.6,3.2,2.9,3.1,2.8,3.4,2.5,2.7,3.5,2.4,3.0,3.3][i])
 lines[j]=','.join(row)
(t/'tests/series.py').write_text('\n'.join(lines)+'\n')
