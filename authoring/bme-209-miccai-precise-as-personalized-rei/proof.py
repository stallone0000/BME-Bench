"""Check retained Docker receipts without rerunning either submission."""
from pathlib import Path
import hashlib,json
from statistics import mean

a = Path(__file__).resolve().parent
task = a.parents[1]/'tasks'/a.name
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

winner=a/'a-controls/r1_winner'
assert digest(winner/'exam.py')=='5a6c6829e5ab8af7e4ef099701438a5cb6c6031513ed6d45f413f3c939297472'
assert digest(winner/'study.py')=='bd8213a0c089a869b41350874396a936f2c7814e9132ab773d4d2acd8618d563'
for p in (a/'dev-verifier').iterdir():
    assert (a/'unseen'/p.name).read_bytes()==p.read_bytes().replace(b'SEED = 620729',b'SEED = 1964792474')

def read(name,reward):
    folder = a/'results'/name
    result = json.loads((folder/'results.json').read_text())
    assert result['reward']==reward==float((folder/'reward.txt').read_text()),name
    if name=='archive':
        assert result['counts']==dict(total=88,**{'pass':88,'fail':0})
        assert all(c['pass'] for c in result['cases'])
    else:
        assert result['counts']['total']==27
        assert all(c['passed'] for c in result['cases'])==bool(reward)
        assert all(c['passed'] for c in result['cases'] if c['id'] in ('worker_execution','memory_budget_3gib','frozen_after_worker'))
    return result

def profiles(d):
    rows=[c for c in d['cases'] if c['family'].startswith('regime_')]
    assert len(rows)==12
    return rows

archive=read('archive',1)
assert archive['summary']['col_means']['col1_miss']==0.4591867916299419
old=read('r1_winner',0)
assert all('forbidden_nonzero' in r['details']['reason'] for r in profiles(old))
assert all(r['passed'] for r in old['cases'] if r['family']=='integrity_and_readout')
assert sum(p['violations'] for c in old['cases'] if c['id'].startswith('joint_audit') for p in c['details']['profiles'])==5929199
print("Recovered winner passed archive and failed all twelve new profiles")
margins=[]
for suite in ['dev','fresh']:
    x,y=[read(suite+n,1) for n in ['1','2']]
    assert x['summary']['output_digest']==y['summary']['output_digest']
    for d in (x,y):
        assert d['summary']['total_verify_sec']<600/4
        assert d['summary']['worker_elapsed_sec']<540/4
        assert d['summary']['peak_rss_mib']<3072
        for col in zip(*(p['details']['col_scores'] for p in profiles(d))):
            margins.append(1-mean(col))
            margins.extend(1-v/1.018 for v in col)
            margins.extend(1-max(col[i:i+2])/1.018 for i in range(0,12,2))
    print(suite,x['summary']['output_digest'])
assert min(margins)>=.15 and max(margins)<=.24
print('Pooled, regime and profile headroom range', min(margins),max(margins))
for control in sorted((a/'a-controls').iterdir()):
    if not control.is_dir(): continue
    d = read(control.name,0)
    rows = profiles(d)
    regimes = len({r['family'] for r in rows if not r['passed']})
    if control.name in ['pooled','two_step','decoupled_or_static']:
        assert all(r['details']['safe_ok'] for r in rows)
        assert all(r['passed'] for r in d['cases'] if not r['family'].startswith(('regime_','aggregate_')))
    if control.name in ['strong_competent_baseline','endpoint_reserve']:
        assert all(c['passed'] for c in d['cases'] if c['family']=='integrity_and_readout' or c['id'].startswith('joint_audit'))
        assert all(r['passed'] or r['details']['reason'].startswith('exposure violations') for r in rows)
    if control.name=='strong_competent_baseline':
        assert regimes>=4
    print(control.name,d['counts']['pass'],regimes,sum(not r['passed'] for r in rows),d['summary']['col_means'])
