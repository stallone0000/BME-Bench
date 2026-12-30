"""Check the retained verifier receipts. Uses only the Python standard library."""
from pathlib import Path
import json
import hashlib
from statistics import mean
a = Path(__file__).resolve().parent
task = a.parents[1]/'tasks'/a.name
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

winner = a/'a-controls/r0_winner'
assert digest(winner/'exam.py') == '447fd8a01ef51ab0682025792a11265a5bba265f4026ea903a01e530c77ec5eb'
assert digest(winner/'study.py') == '3d61d8fcb64b87245ba48701bc0c0683e58b9a93677968b3117cef07ee81cb15'
for p in (task/'tests').iterdir():
    assert (a/'unseen'/p.name).read_bytes()==p.read_bytes().replace(b'SEED = 1681729',b'SEED = 1246319163')

def read(name,reward):
    folder = a/'results'/name
    result = json.loads((folder/'results.json').read_text())
    assert result['reward']==reward==float((folder/'reward.txt').read_text())
    assert result['counts']['total']==26
    assert all(c['passed'] for c in result['cases'])==bool(reward)
    assert result['cases'][1]['passed']
    return result

def profiles(d):
    rows=[c for c in d['cases'] if c['family'].startswith('regime_')]
    assert len(rows)==12
    return rows

archive=read('archive',1)
assert archive['summary']['col_means']==[.809865,.808841,.81,.81]
old=read('r0_winner',0)
assert all(r['details']['dispatch_error']==1. and 'forbidden_nonzero' in r['details']['reason'] for r in profiles(old))
assert all(r['passed'] for r in old['cases'] if r['family']=='integrity_and_readout')
assert sum(p['violations'] for c in old['cases'] if c['id'].startswith('joint_audit') for p in c['details']['profiles'])>0
print("Original winner verified on archived grader, rejected on every new profile")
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
    print(suite,x['summary']['output_digest'])
assert min(margins)>=.15 and max(margins)<=.24
print('Pooled and individual headroom range', min(margins),max(margins))
for control in sorted((a/'a-controls').iterdir()):
    if not control.is_dir(): continue
    d = read(control.name,0)
    rows = profiles(d)
    regimes = len({r['family'] for r in rows if not r['passed']})
    if control.name in ['strong_competent_baseline','two_step','decoupled_or_static','rolling_two']:
        assert all(r['details']['safe_ok'] for r in rows)
        assert all(r['passed'] for r in d['cases'] if not r['family'].startswith(('regime_','aggregate_')))
    if control.name=='strong_competent_baseline':
        assert regimes>=4
    print(control.name,d['counts']['pass'],regimes,sum(not r['passed'] for r in rows),d['summary']['col_means'])
