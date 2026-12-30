from pathlib import Path
import json
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
v=t/'tests/verify.py'
c=t/'environment/CONTRACT.md'
data=json.loads((a/'results/oracle_frozen/results.json').read_text())
assert data['counts']==dict(total=117, **{'pass':117},fail=0)
limits=[['0.068','0.113','0.108','0.031','0.37','0.41'],['0.093','0.155','0.165','0.104','0.62','0.63']]
s=v.read_text()
lines=c.read_text().splitlines()
rows=[i for i,x in enumerate(lines) if x.startswith('| ') and x.count('|')==5 and not x.startswith('| Error')]
assert len(rows)==6
for j,key in enumerate(['global_max','local']):
    old=next(x for x in s.splitlines() if x.startswith(key+' ='))
    s=s.replace(old,key+' = np.array(['+', '.join(limits[j])+'])')
    for i,r in enumerate(rows):
        fields=lines[r].split('|')
        assert float(fields[3+j])>float(limits[j][i])
        fields[3+j]=' '+limits[j][i]+' '
        lines[r]='|'.join(fields)
v.write_text(s)
c.write_text('\n'.join(lines)+'\n')
