from stats import scores
from pathlib import Path
t=Path('../../tasks')/Path.cwd().name
x,y=scores('pre'),scores('pilot')
caps=[]
for name,row in x.items():
    ratio=.821 if name=='Pooled' else .805
    caps.append([round((val+y[name][ax])/(2*ratio),6) for ax,val in row.items()])
(t/'tests/limits.py').write_text('LIMITS = [\n'+''.join('    '+str(r)+',\n' for r in caps)+']\n')
table=''.join('| '+s.replace('->','→')+' | '+' | '.join(f'{x:.6f}' for x in r)+' |\n' for s,r in zip(x,caps))
Path('table').write_text(table)
f=t/'environment/CONTRACT.md'
f.write_text(f.read_text().split('| P→E |')[0]+table)
