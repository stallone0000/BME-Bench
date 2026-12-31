from metrics import rows
from pathlib import Path
import sys
a = Path(__file__).resolve().parents[1]
task = a.parents[1]/'tasks'/a.name
limits = [[round((u+v)/1.61,4) for u,v in zip(x,y)] for x,y in zip(*map(rows,sys.argv[1:]))]
table = ['| Evaluation set | E | Q | A | C | P |','| --- | ---: | ---: | ---: | ---: | ---: |']
names = ['Pooled','Regripping under stronger vibration','Frequent harmonic interruptions and weaker bouts','Heavy contact and stronger motion','Combined shifts, interruptions and rapid bouts']
for name,values in zip(names,limits):
    table.append('| '+name+' | '+' | '.join(f'{v:.4f}' for v in values)+' |')
print(*table,sep='\n')
p=task/'tests/verify.py'
s=p.read_text()
s=s[:s.index('LIMITS = [')]+'LIMITS = [\n'+''.join('    ('+', '.join(f'{v:.4f}' for v in row)+'),\n' for row in limits)+']\n'+s[s.index('POOLED_LIMITS ='):]
p.write_text(s.replace('512.0','304.0').replace('512mib','304mib'))
p=task/'environment/CONTRACT.md'
p.write_text(p.read_text().replace('LIMIT_TABLE','\n'.join(table)).replace('512 MiB','304 MiB'))
