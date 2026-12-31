from pathlib import Path
import hashlib,json,subprocess
root=Path('r1')
task=Path('../../tasks')/Path.cwd().name
subprocess.run(['sha256sum','-c',str((root/'locked.sha256').resolve())],cwd=task,check=True)
def read(tag):
    d=json.loads((root/tag/'results.json').read_text())
    assert d['reward']==float((root/tag/'reward.txt').read_text())
    assert all(c['family']!='internal_error' for c in d['cases'])
    return d
controls='r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop'.split()
oracles=['final-dev','final-fresh','repeat-dev','repeat-fresh']
data={k:read(k) for k in controls+oracles}
for k,d in data.items():
    assert d['suite']==(int((root/'fresh-seed').read_text()) if k.endswith('fresh') else 286101)
    assert d['reward']==int(k in oracles)
    if k in oracles:
        assert d['counts']['pass']==37
        assert d['timing']['total_sec']<=540/4
    if k=='r0_winner':
        assert all(c['passed'] for c in d['cases'] if c['family']=='integrity_interface')
        assert len(d['sites'])>=3
        assert all(not c['passed'] for c in d['cases'] if c['name'].split('_')[0] in d['sites'] and 'value' in c)
        diag=json.loads((root/'compound/diagnostic.json').read_text())
        assert diag['suite']==d['suite'] and len(diag['cohorts'])==10
        for key,cap in diag['limits'].items():
            assert diag['compound'][key]>cap
            assert abs(sum(row[key] for row in diag['cohorts'])/10-diag['compound'][key])<1e-10
    if k=='strong_competent_baseline':
        assert len(d['sites'])==4
        assert all(c['passed'] for c in d['cases'] if c['family'] in ['integrity_interface','resources'])
        assert all(any(c['name'].startswith(s+'_') and not c['passed'] for c in d['cases']) for s in d['sites'])
for file in ['data_load.py','model_load.py']:
    h=hashlib.sha256((Path('a-controls/r0_winner')/file).read_bytes()).hexdigest()
    assert h+'  '+file in (root/'r0_winner/run.log').read_text()
    assert h+'  '+file in (root/'compound/run.log').read_text()
    assert h+'  '+file in (root/'replay/run.log').read_text()
retry=read('replay')
assert retry['suite']==286101 and retry['reward']==0.0
assert retry['counts']['total']==37
assert all(c['passed'] for c in retry['cases'] if c['family'] in ['resources','integrity_interface'])
assert all(not c['passed'] for c in retry['cases'] if c['family'] not in ['resources','integrity_interface'])
assert retry['sites']=={**data['r0_winner']['sites'],'compound':diag['compound']}
data['replay']=retry
for suffix in ['dev','fresh']:
    first,second=(data[p+'-'+suffix] for p in ['final','repeat'])
    for key in ['sites','pooled']:
        assert first[key]==second[key]
def margin(c):
    return 100*(1-c['value']/c['ceiling'])
def measured(d):
    return {c['name']:c for c in d['cases'] if 'value' in c and c['name']!='runtime_budget'}
for k in oracles:
    m=[margin(c) for c in measured(data[k]).values()]
    print(k,len(m),min(m),max(m))
    assert len(m)==26
    assert all(15<=x<=24 for x in m)
print('All release checks passed.')
