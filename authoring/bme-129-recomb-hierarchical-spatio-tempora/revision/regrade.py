"""Re-evaluate unrounded Docker scores after threshold-only edits."""
import json
from pathlib import Path
rootdir=Path('/evidence')
src=Path('/tests/grade.py').read_text()
exec(src.split('\ntry:\n    grade()')[0])
for path in sorted(rootdir.glob('*/results.json')):
    raw=json.loads(path.read_text())['cases']
    if len(raw)!=13 or 'scores' not in raw[-1]:
        continue
    cases.clear()
    print(path.parent.name)
    for (name,p,l,w,*_),row in zip(runs,raw):
        assert name==row['family']
        factor=6*w/(5*l)
        record(name,list(row['scores'].values()),[v*factor if j in (0,2) else v for j,v in enumerate(individual)])
    pooled=[rms(t.tensor(x,dtype=t.double)) for x in zip(*(c['scores'].values() for c in cases))]
    record('pooled',pooled,list(limits.values()))
    for x,y in zip(raw,cases):
        assert x['scores']==y['scores'] and x['passed']==y['passed']
    (Path('/regraded')/(path.parent.name+'.json')).write_text(json.dumps(cases,indent=2))
