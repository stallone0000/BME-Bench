"""Freeze from development only. Exclude validation data from calibration."""
from pathlib import Path
import json, re, statistics, pprint
base=Path(__file__).resolve().parent
task=base.parents[1]/'tasks'/base.name
panels=[json.loads((base/'runs/r2'/name/'results.json').read_text())['metrics'] for name in ('expanded/dev1',)]
regimes=[k for k in panels[0] if k not in ('subjects','Pooled')]
axes=list(panels[0]['Pooled'])
ceilings={}
for scope in regimes+['Pooled']:
    ceilings[scope]={}
    for ax in axes:
        x=panels[0][scope][ax]
        # Fixed development margins by scope.
        lim=x/(.825 if scope=='Pooled' else .815)
        ceilings[scope][ax]=round(lim,4 if ax=='Slew' else 3)
f=task/'tests/workloads.py'
s=f.read_text()
s=s[:s.index('CEILINGS =')]+'CEILINGS = '+pprint.pformat(ceilings,width=128,sort_dicts=False)+'\n\n'+s[s.index('# Build exact'):]
f.write_text(s)
f=task/'environment/CONTRACT.md'
s=f.read_text().split('| Pooled |')[0]
for r in ['Pooled']+regimes:
    s+='| '+' | '.join([r]+[str(ceilings[r][k]) for k in axes])+' |\n'
    print(r,ceilings[r])
f.write_text(s)
