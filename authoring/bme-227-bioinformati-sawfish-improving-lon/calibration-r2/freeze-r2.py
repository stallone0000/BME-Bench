from pathlib import Path
import json,re
root=Path(__file__).parent
def read(tag):
 p=json.loads((root/'r2-results'/tag/'results.json').read_text())
 return [c['details']['value'] for c in p['cases'] if 'value' in c['details']]
a,b=map(read,('calibrate','calibrate2'))
assert len(a)==len(b)==30
limits=[f'{(x+y)/2/(.82 if i<6 else .805):.6f}' for i,(x,y) in enumerate(zip(a,b))]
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
s=s.replace('These must be regular files.', '''These must be regular files. In the extension, the source scan excludes comments and quoted strings and rejects the stream identifiers ifstream, ofstream and fstream, and calls to system, popen, execv, execvp, execve, execl, execlp, execle, fork, socket, connect, fopen, freopen and openat.''')
s=s.replace('probabilities A[j]', 'probabilities P[j]').replace('sum(A)','sum(P)').replace('A[j]', 'P[j]').replace('A[0..3]', 'P[0..3]').replace('B[j]', 'Q[j]').replace('abs(B)', 'abs(Q)').replace('genotype[2*n+i][1]', '`genotype[2*n+i][1]`').replace('470 s','300 s').replace('There is no separate copy state in a child.', 'There is no independent copy-number draw in a child.').replace('site-visit pairs','site-visit pairs').replace('must be finite. At each','must be finite. At each').replace('pairs.\n\n* Tract','pairs.\n* Tract')
p.write_text(s)
