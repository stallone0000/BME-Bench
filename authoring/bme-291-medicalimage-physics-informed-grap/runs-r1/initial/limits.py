"""Freeze once using only designated calibration runs."""
from pathlib import Path
import json
T=Path('../../tasks')/Path.cwd().name
def results(label):
    return json.loads(Path('runs-r1',label,'results.json').read_text())['regime_means']
runs=[results(x) for x in ['cal96a','cal96b','calibration3']]
rows={}
table=''
for key in runs[0]:
    row=[]
    for dev,b,c in zip(*(r[key] for r in runs)):
        center = (3*dev+3*b+2*c)/8
        # Keep the published development margin close to the center of the band.
        center = min(max(center,dev*.962),dev*1.04)
        row.append(round(center/.805,6))
    rows[key]=tuple(row)
    table+='| '+key+' | '+' | '.join(f'{x:.6f}' for x in row)+' |\n'
    print(key, ' '.join(f'{100-100*x/y:.2f}' for x,y in zip(runs[0][key],row)))
p=T/'tests/run_verifier.py'
s=p.read_text()
s=s[:s.index('CONTRACT_LIMITS =')]+ 'CONTRACT_LIMITS = {\n'+''.join(f'    "{k}": {v},\n' for k,v in rows.items())+'}\n\n\n'+s[s.index('def regime('):]
p.write_text(s)
p=T/'environment/CONTRACT.md'
sep='|---|---:|---:|---:|---:|---:|---:|\n'
p.write_text(p.read_text().split(sep)[0]+sep+table)
Path('table').write_text(table)
