from pathlib import Path
import re,hashlib,json
t=Path('../../../tasks')/Path.cwd().parent.name
for line in Path('../PUBLIC-HANDOFF.md').read_text().splitlines():
    if re.match('^[a-f0-9]{64}  ',line):
        key,name=line.split('  ')
        assert hashlib.sha256((t/name).read_bytes()).hexdigest()==key
status=json.loads(Path('../A-STATUS.json').read_text())
assert status['status']=='ready_for_b' and status['round']==1
admissions=0
for k,r in {**status['oracle'],**status['controls']}.items():
    d=json.loads(Path(k,'results.json').read_text())
    assert d['reward']==r
    if r==0:continue
    grouped=d['metrics']['per_regime']
    for axis in d['metrics']['pooled']:
        vals=[v[axis] for v in grouped.values()]
        assert sum(vals)/len(vals)==d['metrics']['pooled'][axis]
        assert max(vals)==d['metrics']['worst'][axis]
    for v in d['metrics']['history'].values():
        a=v['admissions']
        assert len(a)==12 and max(a)<=4
        for i in range(0,12,3):
            assert sum(a[i:i+3])<=9
        admissions+=sum(a)
print("Final scores, status, budget checks and public hashes agree. Admissions across all oracle runs",admissions)
