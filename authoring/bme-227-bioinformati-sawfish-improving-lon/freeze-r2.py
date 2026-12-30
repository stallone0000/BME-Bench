from pathlib import Path
import json,re
root=Path(__file__).parent
def read(tag):
 p=json.loads((root/'r2-results'/tag/'results.json').read_text())
 return [c['details']['value'] for c in p['cases'] if 'value' in c['details']]
a,b,c=map(read,('calibrate','calibrate2','fresh'))
assert len(a)==len(b)==30
limits=[f'{(x+y+z)/3/(.82 if i<6 else .805):.6f}' for i,(x,y,z) in enumerate(zip(a,b,c))]
groups=[limits[i:i+6] for i in range(0,30,6)]
p=Path('tests/verifier.cpp')
s=p.read_text()
s=s[:s.index('    {',s.index('LIMITS['))]+',\n'.join('    {'+', '.join(g)+'}' for g in groups)+s[s.index('\n};',s.index('LIMITS[')):]
p.write_text(s.replace('    std::vector<std::array<std::array<int,2>,2>> earlier(n);','  std::vector<std::array<std::array<int,2>,2>> earlier(n);',1))
p=Path('environment/CONTRACT.md')
s=p.read_text()
table='| Group | GErr | GBrier | Path | Cis | Tract | Shift |\n|---|---:|---:|---:|---:|---:|---:|\n'
for group,row in zip(['Pooled','1','2','3','4'],groups):table+='| '+group+' | '+' | '.join(row)+' |\n'
s=s[:s.index('| Group |')]+table+'\n'+s[s.index('## Interface'):]
print(table)
p.write_text(s)
