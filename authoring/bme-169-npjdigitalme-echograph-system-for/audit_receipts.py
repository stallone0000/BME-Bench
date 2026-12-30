"""Fail if a stale grader, holdout edit, public hash or control receipt is mixed in."""
import json, re, hashlib
from pathlib import Path
a=Path(__file__).resolve().parent
task=a.parents[1]/'tasks'/a.name
public=(a/'PUBLIC-HANDOFF.md').read_text().split('```')[1].strip().splitlines()
assert len(public)==10
for r in public:
    h,f=r.split('  ')
    assert hashlib.sha256((task/f).read_bytes()).hexdigest()==h
for f in ('reader.py','rewards.py','relation.py','utils.py','LICENSE'):
    assert (task/'environment'/f).read_bytes()==(a.parents[1]/'easy-pool'/(a.name+'__round-1')/'environment'/f).read_bytes()
profile_names=['pressure','cascade','contention','drift']
rows=[l[1:-1].split('|') for l in (task/'environment/CONTRACT.md').read_text().splitlines() if l.startswith('|')]
assert rows[0][2:]==profile_names
known={row[0].lower():list(map(float,row[1:])) for row in rows[2:]}
assert len(known)==6
names=['dev1','dev2','fresh1','fresh2','r1_winner','strong_competent_baseline','decoupled_or_static']
for name in names:
    data=json.loads((a/'results'/(name+'.json')).read_text())
    assert len(data['cases'])==64
    scopes=['pooled_sla_and_resources']+list(data['metrics']['regimes'])
    sample=[c['detail'].split(' ')[0] for c in data['cases'] if c['name']=='stream_execution']
    assert sample==['80','80','144','80']
    gates=[c for c in data['cases'] if 'ceiling' in c.get('metrics',{})]
    assert len(gates)==30
    for case in gates:
        col=scopes.index(case['family'])
        axis=case['name'].split('_')[-1]
        v=case['metrics']
        assert v['ceiling']==known[axis][col]
        assert case['passed']==(v['value']<=known[axis][col])
        assert abs(v['headroom_pct']-100*(1-v['value']/v['ceiling']))<1e-9
print('Ten public hashes, five original files, sample counts and 210 numeric checks verified.')
