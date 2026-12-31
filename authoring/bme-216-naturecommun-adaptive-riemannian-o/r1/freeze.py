import json,sys
from pathlib import Path
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
def rows(run):
 m=json.load(open(a/'r1'/run/'results.json'))['metrics']
 return [[r[k] for k in 'ABCDEF'] for r in (m['pooled'],*m['regimes'].values())]
limits=[]
for i,(d,d2) in enumerate(zip(rows('dev0'),rows('dev1'))):
 row=[]
 for x,y in zip(d,d2):
  cap=(x+y)/2/(.818 if i==0 else .802)
  cap=max(x/.842,min(x/.765,cap))
  row.append(float(f'{cap:.3g}'))
 limits.append(row)
def write(limits):
 table=['| Scope | A (µm) | B (µm) | C | D | E (µm) | F (µm) |','|---|---:|---:|---:|---:|---:|---:|']
 for label,row in zip(['Pooled','Local expansion','Chromatic drift','Axial anisotropy','Blur mismatch','Combined stress'],limits):
  table.append('| '+label+' | '+' | '.join(map(str,row))+' |')
 contract=t/'environment/CONTRACT.md'
 s=contract.read_text()
 start=s.index('TABLE') if 'TABLE' in s else s.index('| Scope |')
 s=s[:start]+'\n'.join(table)+s[s.index('\n\nThe host also'):]
 contract.write_text(s.replace('float32.\nBoth final','float32.\n\nBoth final'))
 v=t/'tests/verify_bme216.py'
 s=v.read_text()
 s=s[:s.index('POOLED_LIMITS =')]+f'POOLED_LIMITS = dict(zip("ABCDEF", {limits[0]}))\nREGIME_LIMITS = [dict(zip("ABCDEF", row)) for row in (\n'+''.join(f'    {r},\n' for r in limits[1:])+')]\n\n'+s[s.index('FACE_LIMIT ='):]
 v.write_text(s)
 print(*table,sep='\n')
if __name__=='__main__':write(limits)
