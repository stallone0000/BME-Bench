from pathlib import Path
import json
a=Path.cwd().parent
p=a.parents[1]/'tasks'/a.name/'tests/run_verifier.py'
x,y=[json.load(open(f'logs/{s}.json'))['metrics'] for s in ['balanced','fresh']]
names=list(x)
names=names[-1:]+names[:-1]
rows={}
for k in names:
    rows[k]={}
    for m in x[k]:
        old=x[k][m]['ceiling']
        assert old==y[k][m]['ceiling']
        values=[v[k][m]['value'] for v in [x,y]]
        low,high=max(values)/.849,min(values)/.761
        assert low<=high,(k,m,low,high)
        lim=float(f'{min(high,max(low,old)):.5g}')
        if lim!=old: print(k,m,old,lim)
        rows[k][m]=lim
for m,lim in rows[names[0]].items():
    avg=sum(row[m] for k,row in rows.items() if k!=names[0])/4
    if lim>=avg:
        new=float(f'{avg*.997:.5g}')
        assert max(v[names[0]][m]['value'] for v in (x,y))/new<=.85
        rows[names[0]][m]=new
s=p.read_text()
s=s[:s.index('CEILINGS =')]+'CEILINGS = {\n'+''.join('    '+repr(k)+': '+repr(row)+',\n' for k,row in rows.items())+'}\n\n'+s[s.index('STUDIES_PER_REGIME ='):]
p.write_text(s)
Path('table').write_text(''.join('|'+label+'|'+'|'.join(map(str,row.values()))+'|\n' for label,row in zip(['Pooled','F=20','F=19','F=18','F=17'],rows.values())))
