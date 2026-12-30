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
        frozen=statistics.mean(m['means'][ax] for m in panels[0]['subjects']
                               if m['index']<48 and (m['regime']==scope or scope=='Pooled'))
        # Shrink the individual development estimates towards the joint
        # mean, reserving a smaller allowance for pooled error.
        if scope!='Pooled':
            lim=(.50*x+.50*y)/.800
            lim=min(frozen/.79,max(lim,frozen/.84))
        else:
            lim=max((x+y)/2/.818,frozen/.84)
            lim=min(lim,statistics.mean(ceilings[r][ax] for r in regimes)*.985)
        ceilings[scope][ax]=round(lim,4 if ax=='Slew' else 3)
f=task/'tests/workloads.py'
s=f.read_text()
s=s[:s.index('CEILINGS =')]+'CEILINGS = '+pprint.pformat(ceilings,width=128,sort_dicts=False)+'\n\n'+s[s.index('# Build exact'):]
f.write_text(s)
f=task/'environment/CONTRACT.md'
s=f.read_text().split('| Pooled |')[0]
for r in ['Pooled']+regimes:
    s+='| '+' | '.join([r]+[str(ceilings[r][k]) for k in axes])+' |\n'
    print(r,*[round(100*(1-statistics.mean(m['means'][ax] for m in panels[0]['subjects'] if m['index']<48 and (m['regime']==r or r=='Pooled'))/ceilings[r][ax]),2) for ax in axes])
f.write_text(s)
