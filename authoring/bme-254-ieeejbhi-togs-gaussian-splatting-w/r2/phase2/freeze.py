from pathlib import Path
import json,sys,subprocess
d=Path(__file__).resolve().parent
a=d.parent
p=a.parents[1]/'tasks'/a.name/'tests/run_verifier.py'
s=p.read_text()
runs=[json.loads(Path(f).read_text())['metrics'] for f in sys.argv[1:]]
names=list(runs[0])
names=names[-1:]+names[:-1]
rows={}
for i,k in enumerate(names):
    rows[k]={}
    for m in runs[0][k]:
        values=[dct[k][m]['value'] for dct in runs]
        low,high=max(values)/.849,min(values)/.761
        if low>high:print(k,m,low,high,'INCOMPATIBLE')
        target=max(values)/(.805 if i==0 else .775)
        rows[k][m]=float(f'{max(low,min(high,target)):.5g}')
for m,lim in rows[names[0]].items():
    avg=sum(row[m] for k,row in rows.items() if k!=names[0])/4
    assert lim<avg,(m,lim,avg)
s=s[:s.index('CEILINGS =')]+'CEILINGS = {\n'+''.join('    '+repr(k)+': '+repr(row)+',\n' for k,row in rows.items())+'}\n\n'+s[s.index('STUDIES_PER_REGIME ='):]
p.write_text(s)
(d/'table').write_text(''.join('|'+label+'|'+'|'.join(map(str,row.values()))+'|\n' for label,row in zip(['Pooled','F=20','F=19','F=18','F=17'],rows.values())))
subprocess.run(['python3',str(d/'public.py')],check=True)
print((d/'table').read_text())
