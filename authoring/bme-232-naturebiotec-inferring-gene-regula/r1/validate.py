"""Validate raw Docker results, published tables and exact replay."""
from pathlib import Path
import json, hashlib, ast
r=Path(__file__).resolve().parent
a=r.parent
task=a.parents[1]/'tasks'/a.name
# Compare the published scoring table with worker constants without importing the worker.
contract=(task/'environment/CONTRACT.md').read_text()
caps=[float(v) for line in contract.splitlines() if line.startswith(('| Regime','| Pooled'))
      for v in line.split('|')[2:-1]]
source=(task/'tests/verify_worker.py').read_text()
assert caps==[x for row in ast.literal_eval(source.split('CAPS = np.array(')[1].split(')')[0]) for x in row]
assert len(caps)==25
for item in (r/'frozen.sha256').read_text().splitlines():
    h,name=item.split()
    assert hashlib.sha256((task/name).read_bytes()).hexdigest()==h,name

def load(name):
    data=json.loads((r/name/'results.json').read_text())
    assert data['reward']==float((r/name/'reward.txt').read_text())
    return data

def losses(data):
    return [c['metrics']['loss'] for c in data['cases'] if 'loss' in c.get('metrics',{})]

def check(name,good):
    data=load(name)
    assert data['reward']==float(good)
    values=losses(data)
    if values:
        assert len(values)==25
        margins=[100*(1-x/y) for x,y in zip(values,caps)]
        failures=[sum(x<0 for x in margins[n:n+5]) for n in range(0,25,5)]
        assert all(c['passed'] for c in data['cases'] if 'loss' not in c.get('metrics',{}))
        print(name, data['elapsed_sec'],min(margins),max(margins),failures)
        if good:
            assert data['counts']['pass']==49 and min(margins)>=15 and max(margins)<=24
            assert data['elapsed_sec']<=150
            assert caps==[c['metrics']['cap'] for c in data['cases'] if 'loss' in c.get('metrics',{})]
        else:
            assert caps==[c['metrics']['cap'] for c in data['cases'] if 'loss' in c.get('metrics',{})]
            assert failures==[5]*5
    return values

trial=json.loads((a/'HARBOR-SOL62M-R0.json').read_text())['attempts'][0]['trial_dir']
old=json.loads((Path(trial)/'verifier/results.json').read_text())
assert old['reward']==load('replay')['reward']==1
assert old['cases'][:-1]==load('replay')['cases'][:-1]
assert old['cases'][-1]['id']=='peak_rss_budget'
for name in ('moment_drift','marginal_map'):
    data=load(name)
    assert data['reward']==0.0
    assert len(losses(data))==25
    assert all(c['passed'] for c in data['cases'] if 'loss' not in c.get('metrics',{}))
    assert caps==[c['metrics']['cap'] for c in data['cases'] if 'loss' in c.get('metrics',{})]
    if name=='marginal_map':
        assert [c['id'] for c in data['cases'] if not c['passed']]==['regime_02_tf']
for name in ('r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop'):
    v=check(name,False)
    if name not in ('standalone_bypass','nop'):
        assert v
for label in ('dev','holdout'):
    assert check(label+'-1',True)==check(label+'-2',True)
seed=(r/'holdout-seed').read_text().strip()
for num in (1,2):
    assert source.replace('SEED = 913017','SEED = '+seed)==(r/f'holdout-{num}-tests/verify_worker.py').read_text()
print('All validations passed.')
