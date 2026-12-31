"""Independent checks of raw Docker transcripts against published limits."""
import hashlib
import json
import re
import statistics
from pathlib import Path

here = Path(__file__).resolve().parent
base = here.parent
task = base.parents[1]/'tasks'/base.name
log = here / 'logs'
contract = (task/'environment/CONTRACT.md').read_text()
fields = ['preserve','repair','focal','survival','withdrawal']
limits = {}
for line in contract.splitlines():
    if line.startswith('| ') and line.split('|')[1].strip().lower() in ('pooled','referral','normalization','contamination','attrition'):
        key,*numbers = [s.strip() for s in line.strip('|').split('|')]
        limits[key.lower()] = dict(zip(fields,map(float,numbers),strict=True))
assert len(limits)==5

def read(name, expect):
    raw = (log/(name+'.log')).read_text()
    header, body = raw.split('BEGIN_RESULT\n')
    result = json.loads(body)
    assert float(header.splitlines()[-1]) == expect
    assert result == json.loads((log/(name+'.json')).read_text())
    assert result['counts']['total']==len(result['cases'])
    assert (result['counts']['fail']==0) == bool(expect)
    assert 'VERIFIER_SUMMARY reward='+str(expect) in header
    m,s = re.search(r'real\s+(\d+)m([\d.]+)s',header).groups()
    source = (here/('model.py' if expect else name+'/survival.py')).read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    assert digest+'  survival.py' in header
    data = {'reward':expect, 'wall':60*int(m)+float(s), 'sha256':digest,
            'counts':result['counts'],'resources':result['resources']}
    if name=='nop':
        assert 'NotImplementedError' in body
        return data
    assert result['counts']['total']==38
    assert all(c['status']=='pass' for c in result['cases'] if not c['family'].startswith(('regime_','pooled_')))
    values = dict(pooled=result['pooled'],**result['regimes'])
    assert values.keys()==limits.keys()
    for f in fields:
        assert abs(statistics.mean(v[f] for v in result['regimes'].values()) - values['pooled'][f])<1e-14
        assert limits['pooled'][f] < statistics.mean(l[f] for k,l in limits.items() if k!='pooled')
    data['scores'] = values
    data['headroom'] = {k:{f:100*(1-v[f]/limits[k][f]) for f in fields} for k,v in values.items()}
    for k, v in values.items():
        for f, x in v.items():
            case, = [c for c in result['cases'] if c['name']==k+'_'+f]
            assert (case['status']=='pass')==(x<=limits[k][f])
            assert f"<= {limits[k][f]:.5f}" in case['detail']
    data['failed_regimes'] = [k for k,d in data['headroom'].items() if k!='pooled' and min(d.values())<0]
    if expect:
        assert data['wall']*4 <= 550
        assert 'Interface OK' in header
    else:
        assert len(data['failed_regimes'])==4
    return data

for f in ('worker.py','test.sh','verify.py','regimes.py'):
    d,v=[(p/f).read_text() for p in (task/'tests',here/'validation')]
    assert re.sub('seed_base=[0-9]+','',d)==re.sub('seed_base=[0-9]+','',v)
    if f=='regimes.py':
        def seeds(s):
            return {int(b)+997*i for b in re.findall(r'seed_base=(\d+)',s) for i in range(8)}
        assert len(seeds(d)|seeds(v))==64

summary={'limits':limits}
for suite in ('dev','fresh'):
    one,two = [read(suite+str(i),1.0) for i in (1,2)]
    assert one['scores']==two['scores']
    summaries = [min(one['headroom'][k][f] for k in one['headroom'] if k!='pooled') for f in fields]
    summaries += list(one['headroom']['pooled'].values())
    all_values = [x for v in one['headroom'].values() for x in v.values()]
    print(suite,'binding',min(summaries),max(summaries),'all',min(all_values),max(all_values))
    assert min(summaries)>=15 and max(summaries)<=24
    assert min(all_values)>=15 and max(all_values)<=28
    summary[suite]=[one,two]
for control in ('r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop'):
    summary[control]=read(control,0.0)
(log/'audit.json').write_text(json.dumps(summary,indent=2)+'\n')
