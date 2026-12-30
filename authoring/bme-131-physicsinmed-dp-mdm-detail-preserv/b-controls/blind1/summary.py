import json,datetime
from pathlib import Path
base=Path(__file__).resolve().parent
task=base.parent.parent.name
for mode in ('oracle','nop','strong','archived','naive','standalone','crash','nan','malformed'):
    if mode in ('oracle','nop'):
        job=Path('synth/b-verify-jobs')/(task+'-'+mode)
        for path in job.glob('*/verifier/results.json'):
            (base/(mode+'.json')).write_bytes(path.read_bytes())
            if (path.parent.parent/'result.json').exists():
                trial=json.loads((path.parent.parent/'result.json').read_bytes())
                print(mode,trial['verifier'],trial['exception_info'],(path.parent/'reward.txt').read_text())
    path=base/(mode+'.json')
    if not path.exists() or not path.stat().st_size: continue
    data=json.loads(path.read_bytes())
    print(mode,data['counts'])
    rows=[c for c in data['cases'] if 'protocol' in c]
    if not rows: continue
    print('time',sum(c.get('seconds',0) for c in data['cases']))
    for group in ('mean','staggered','periodic','late','bursts'):
        sub=[r for r in rows if group=='mean' or r['protocol']==group]
        if sub:
            print(group,*['%.7f'%((sum(x)/len(x)) if group=='mean' else max(x)) for x in zip(*(r['metrics'].values() for r in sub))])
