from check import *
import re
from hashlib import sha256
from pathlib import Path
public=(here.parent/'PUBLIC-HANDOFF.md').read_text()
for h,f in re.findall(r'^([a-f0-9]{64})  (.*)$',public,re.M):
    assert sha256((task/f).read_bytes()).hexdigest()==h
doc=(task/'environment/CONTRACT.md').read_text()
rows=[list(map(float,l.split('|')[2:-1])) for l in doc.splitlines() if 'maximum |' in l or 'Pooled mean |' in l]
assert limits==rows
for suite in ('verified-dev','verified-holdout'):
    for run in (1,2):
        name=f'{suite}-{run}'
        path=here/name
        if not (path/'reward.txt').exists(): continue
        f=task/'tests/scans.py'
        seed={'verified-dev':'392911','verified-holdout':'84529031'}[suite]
        digest=sha256(f.read_text().replace('392911+i',seed+'+i').encode()).hexdigest()
        assert digest+'  /tests/scans.py' in (path/'hashes').read_text()
        d=load(name)
        print(name,d['counts'],[round(v,3) for v in map(min,zip(*margins(summary(d))))])
        for i,c in enumerate(d['cases'][1:25]):
            assert c['passed']==all(v<=u for v,u in zip(c['metrics'].values(),rows[1+i//6]))
        assert d['cases'][-2]['name']=='replay' and d['cases'][-2]['passed']
print('Public digests, limits and recorded suite identities verified')
