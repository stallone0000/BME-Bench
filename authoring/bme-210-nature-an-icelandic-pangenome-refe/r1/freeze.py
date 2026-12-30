import json
from pathlib import Path
root=Path(__file__).resolve().parents[3]/'tasks'/Path(__file__).resolve().parents[1].name
axes='Location Path Minor Mixed Transmission Dosage'.split()
def rows(f):
 return [[c['metrics'][m] for m in axes] for c in json.load(open(f+'.json'))['cases'][-7:]]
dev,cal=rows('pilot2'),rows('calibration')
limits=[]
for a,b in zip(dev,cal):
 limits.append([round((x+y)/1.61,4) for x,y in zip(a,b)])
print(limits)
for f in ('pilot2','calibration','pilot2_strong'):
 print(f)
 for a,l in zip(rows(f),limits):print([round(100-100*x/y,2) for x,y in zip(a,l)])
v=root/'tests/verify.py'
s=v.read_text()
s=s[:s.index('CEILINGS =')]+ 'CEILINGS = [\n'+''.join('    '+str(l)+',\n' for l in limits)+']\n'+s[s.index('LIMITS_POOLED ='):]
v.write_text(s)
p=root/'environment/CONTRACT.md'
table=['| Scope | Location | Path | Minor path | Mixed | Transmission | Dosage |','|---|---:|---:|---:|---:|---:|---:|']
for i,l in enumerate(limits):
 table.append('| '+(str(i) if i<6 else 'Pooled')+' | '+' | '.join(f'{x:.4f}' for x in l)+' |')
p.write_text(p.read_text().replace('TABLE','\n'.join(table)))
