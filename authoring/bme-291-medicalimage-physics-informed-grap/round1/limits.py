"""Freeze once using only designated calibration runs."""
from pathlib import Path
import json
T=Path('../../tasks')/Path.cwd().name
def results(label):
    return json.loads(Path('runs-r1',label,'results.json').read_text())['regime_means']
runs=[results(x) for x in ['cal144a','cal96b','calibration3','cal144c']]
rows={}
table=''
for key in runs[0]:
    row=[]
    for dev,b,c,stress in zip(*(r[key] for r in runs)):
        mean = (9*dev+6*b+4*c+9*stress)/28
        # Center on the full calibration population. Guard the extremes of
        # the development and stress tests while retaining a 0.5-point buffer.
        lo,hi=max(dev,stress)/.845,min(dev,stress)/.765
        assert lo<hi
        row.append(round(min(max(mean/.805,lo),hi),6))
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
