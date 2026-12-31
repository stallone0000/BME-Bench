from pathlib import Path
import re
t=Path('../../tasks')/Path.cwd().name
p=t/'tests/verifier_core.py'
q=t/'environment/CONTRACT.md'
s=p.read_text()
m=q.read_text()
for key,row in dict(pooled=(7.50,13.25,8.48,8.22,8.20),
                    motion=(6.95,10.40,7.22,6.95,7.15),
                    response=(6.95,14.55,8.55,8.25,8.30),
                    clearance=(7.80,12.35,8.30,7.78,7.80),
                    compound=(8.80,16.50,10.35,10.15,9.95)).items():
    prefix='POOLED_CEILING = ' if key=='pooled' else '    "'+key+'": '
    line=next(l for l in s.splitlines() if l.startswith(prefix))
    s=s.replace(line,prefix+'dict(zip(METRIC_KEYS, '+str(row)+'))'+('' if key=='pooled' else ','))
    line=next(l for l in m.splitlines() if l.startswith('| '+key.capitalize()+' |'))
    m=m.replace(line,'| '+key.capitalize()+' | '+' | '.join(f'{x:.2f}' for x in row)+' |')
p.write_text(s)
q.write_text(m)
