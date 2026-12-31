"""Recheck final Docker submissions, frozen contract, metrics and provenance."""
from pathlib import Path
import hashlib
import json
import re

base = Path(__file__).resolve().parent
task = base.parent.parent/'tasks'/base.name
results = base/'r2-results'
keys = 'part depth_mm joint_rad velocity acceleration'.split()
controls = 'r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop fixed_mount distal_only'.split()
oracles = 'dev dev_repeat fresh fresh_repeat'.split()
sha = lambda data: hashlib.sha256(data).hexdigest()
fresh = (results/'holdout-seed').read_text().strip()
assert fresh not in ('173853389','341871','152558747698720','41469332810652')
limits = {}
for line in (task/'environment/CONTRACT.md').read_text().strip().splitlines()[-5:]:
    _,scope,*vals,_ = line.split('|')
    limits[scope.strip().lower()] = dict(zip(keys, map(float,vals),strict=True))
assert all(sum(row[k] for name,row in limits.items() if name!='pooled')/4 > limits['pooled'][k] for k in keys)

def margins(d):
    return {n:{k:100*(1-d['metrics'][n][k]/c) for k,c in row.items()} for n,row in limits.items()}

def binding(d):
    # The two simultaneous locks are the pooled error ratio and
    # max_regime(error_regime / limit_regime), separately for each metric.
    m=margins(d)
    return list(m['pooled'].values())+[min(row[k] for n,row in m.items() if n!='pooled') for k in keys]

def violations(d):
    return {n:[k for k,v in row.items() if v<0] for n,row in margins(d).items()}

def check(run):
    folder=results/run
    d=json.loads((folder/'results.json').read_text())
    archive=run=='archived_replay'
    assert d['reward']==float((folder/'reward.txt').read_text())==float(run in oracles or archive),run
    assert not d['runtime']['fatal_error'],run
    if archive:
        assert d['counts']['pass']==58
        assert d['metrics']==json.loads((results/'original-results.json').read_text())['metrics']
    elif run!='nop':
        assert d['counts']['total']==44
        vals=[(c['value'],c['ceiling']) for c in d['cases'] if 'ceiling' in c]
        expect=[(d['metrics'][n][k],limits[n][k]) for n in d['metrics'] for k in keys]
        assert vals==expect and len(vals)==25
        for c in d['cases']:
            if 'ceiling' in c:
                assert c['passed']==(c['value']<=c['ceiling'])
            elif run!='standalone_bypass':
                assert c['passed'], (run,c)
    if run=='nop':
        assert any('NotImplementedError' in c['detail'] for c in d['cases'])
    if run=='standalone_bypass':
        assert any(c['name']=='optical_displacement_response' and not c['passed'] for c in d['cases'])
    if run in oracles:
        assert d['runtime']['elapsed_sec']<=120
        assert all(15<=v<=28 for r in margins(d).values() for v in r.values()),margins(d)
        assert all(15<=v<=24 for v in binding(d)),binding(d)
        print(run, 'all margins', min(min(r.values()) for r in margins(d).values()),max(max(r.values()) for r in margins(d).values()),'binding',binding(d))
    if run in controls and run!='nop':
        assert sum(bool(v) for k,v in violations(d).items() if k!='pooled')==4
    sub = task/'solution' if run in oracles else base/'a-controls'/('r1_winner' if archive else run)
    test = task/'tests' if not archive else base.parent.parent/'easy-pool'/(base.name+'__round-1')/'tests'
    manifest=(folder/'manifest').read_text().splitlines()[2:]
    assert len(manifest)==len(list(test.iterdir()))+len(list(sub.iterdir()))
    for line in manifest:
        digest,name=line.split()
        root, filename=name.split('/')
        data=((test if root=='tests' else sub)/filename).read_bytes()
        if run.startswith('fresh') and filename=='suite_gen.py':
            data=re.sub(b'MASTER_SEED = [0-9]+',b'MASTER_SEED = '+fresh.encode(),data)
        assert digest==sha(data),(run,name)
    return d

if __name__=='__main__':
    assert 'identical' in (results/'ops.log').read_text()
    freeze=(results/'freeze.sha256').read_text().splitlines()
    assert len(freeze)==sum(p.is_file() for p in task.rglob('*'))
    for line in freeze:
        digest,name=line.split()
        assert sha((task/name).read_bytes())==digest,name
    receipt=json.loads((base/'a-controls/r1_winner/receipt.json').read_text())
    assert sha((base/'a-controls/r1_winner/action_utils.py').read_bytes())==receipt['module_sha256']
    original=base.parent.parent/'easy-pool'/(base.name+'__round-1')/'environment'
    for name in ['action_utils.py','smoke.py','Dockerfile','LICENSE']:
        assert (original/name).read_bytes()==(task/'environment'/name).read_bytes()
    data={run:check(run) for run in oracles+controls+['archived_replay']}
    assert data['r1_winner']['counts']['fail']==25
    proof={'winner_module_sha256':receipt['module_sha256'],'original_metrics_match':True}
    for run in ['dev','fresh']:
        assert data[run]['metrics']==data[run+'_repeat']['metrics']
        proof[run]=margins(data[run])
    for run in controls:
        if run!='nop':
            proof[run]=violations(data[run])
    (results/'checks.json').write_text(json.dumps(proof,indent=2)+'\n')
    print('Receipt checks passed')
