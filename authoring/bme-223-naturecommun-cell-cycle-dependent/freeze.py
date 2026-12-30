"""Publish the pre-holdout calibration from the two independent-solver pilots."""
import json
from pathlib import Path
root=Path(__file__).resolve().parent
t=root.parents[1]/'tasks'/root.name
runs=[json.loads((root/'repair'/k/'results.json').read_text()) for k in ['sizing','pilot2']]
keys=['bridge','linear','circle','phase_pair','dosage']
for run in runs:
    assert len(run['metrics'])==11
    assert all(c['pass'] for c in run['cases'] if ' <= ' not in c['detail'])
limits={}
for name in runs[0]['metrics']:
    limits[name]=[f"{sum(d['metrics'][name][k] for d in runs)/2/.805:.8f}" for k in keys]
    print(name,*[round((1-runs[0]['metrics'][name][k]/float(v))*100,2) for k,v in zip(keys,limits[name])])
p=t/'tests/grader.cpp'
s=p.read_text()
i=s.index('\n',s.index('static const double CEILINGS'))
j=s.index('\n};',i)
p.write_text(s[:i]+'\n'+',\n'.join('  {'+', '.join(row)+'}' for row in limits.values())+s[j:])
p=t/'environment/CONTRACT.md'
s=p.read_text().replace('There are six scored panels of 9,000 independent calls each.', 'There are ten scored panels of independent calls. Inversions, circles, mixed and proximal rupture each contain 18,000 calls. Homolog cancellation contains 27,000. Each remaining panel contains 9,000.').replace('equally over panels for the pooled score', 'equally over the ten scored panels for the pooled score, regardless of panel size')
i=s.index('| Pooled')
j=s.index('\n\nReward',i)
p.write_text(s[:i]+'\n'.join('| '+name.replace('_',' ').capitalize()+' | '+' | '.join(row)+' |' for name,row in limits.items())+s[j:])
