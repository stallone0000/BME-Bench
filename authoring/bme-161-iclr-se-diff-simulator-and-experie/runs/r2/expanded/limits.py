"""Freeze from development only. Exclude validation data from calibration."""
from pathlib import Path
import json, re, statistics, pprint
base=Path(__file__).resolve().parent
task=base.parents[1]/'tasks'/base.name
panels=[json.loads((base/'runs/r2'/name/'results.json').read_text())['metrics'] for name in ('pilot7','pilot8')]
regimes=[k for k in panels[0] if k not in ('subjects','Pooled')]
axes=list(panels[0]['Pooled'])
ceilings={}
for scope in regimes+['Pooled']:
    ceilings[scope]={}
    for ax in axes:
        x,y=[panel[scope][ax] for panel in panels]
        # Two equally weighted independent calibration panels.
        lim=(x+y)/2/(.817 if scope=='Pooled' else .804)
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
