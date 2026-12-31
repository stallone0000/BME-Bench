"""Recheck round-one results, including solver identity and numerical margins."""
from pathlib import Path
import hashlib
import json
import re

base = Path(__file__).resolve().parent
task = base.parent.parent/'tasks'/base.name
results = base/'r1-results'
keys = 'part depth joint velocity acceleration'.split()
controls = 'r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop'.split()
oracles = 'dev dev_repeat fresh fresh_repeat'.split()
sha = lambda data: hashlib.sha256(data).hexdigest()
fresh = (results/'holdout-seed').read_text().strip()
for line in (results/'freeze.sha256').read_text().splitlines():
    digest,name = line.split()
    assert sha((task/name).read_bytes())==digest,name

def row(z):
    return [z[k] for k in keys]

def check(run):
    folder = results/run
    d = json.loads((folder/'results.json').read_text())
    assert d['reward']==float((folder/'reward.txt').read_text())==float(run in oracles or run=='archived_replay')
    if run=='archived_replay':
        assert d['counts']['pass']==83
        assert d["metrics"]==json.loads((results/"original-results.json").read_text())["metrics"]
    else:
        assert d['counts']['total']==47
    if run in oracles:
        assert d['runtime']['worker_sec'] < 120 and d['runtime']['total_verify_sec'] < 150
    if run in oracles + controls[:2]:
        assert d['families']['contract_integrity']['fail']==0
    sub = task/'solution' if run in oracles else base/'a-controls'/('r0_winner' if run=='archived_replay' else run)
    test = task/'tests' if run!='archived_replay' else base.parent.parent/'easy-pool'/(base.name+'__round-0')/'tests'
    for line in (folder/'manifest').read_text().splitlines()[2:]:
        digest,name=line.split()
        root, filename=name.split('/')
        data=((test if root=='tests' else sub)/filename).read_bytes()
        if run.startswith('fresh') and filename=='suite_gen.py':
            data=re.sub(b'MASTER_SEED = [0-9]+',b'MASTER_SEED = '+fresh.encode(),data)
        assert digest==sha(data),(run,name)
    return d

def binding(d):
    m=d['metrics']
    return row(m['pooled'])+[max(x[k] for x in m['regimes'].values()) for k in keys]

def violations(d):
    m=d['metrics']
    return {reg:[k for k in keys if x[k]>m['ceilings']['regime'][k]] for reg,x in m['regimes'].items()}

if __name__=='__main__':
    data={run:check(run) for run in oracles+controls+['archived_replay']}
    proof={}
    assert 'identical' in (results/'ops.log').read_text()
    for run in ['dev','fresh']:
        assert data[run]['metrics']==data[run+'_repeat']['metrics']
        c=data[run]['metrics']['ceilings']
        limits=row(c['pooled'])+row(c['regime'])
        for line,label,expected in zip((task/'environment/CONTRACT.md').read_text().splitlines()[-2:],['Pooled','Every regime'],[limits[:5],limits[5:]]):
            assert label in line and list(map(float,line.split('|')[2:-1]))==expected
        margins=[100*(1-x/y) for x,y in zip(binding(data[run]),limits)]
        print(run,' '.join(f'{x:.2f}%' for x in margins))
        assert min(margins)>=15 and max(margins)<=24,margins
        proof[run]=margins
    for run in controls[:3]:
        fails=violations(data[run])
        print(run,fails)
        assert len(fails)==6
        assert sum(bool(v) for v in fails.values())>=4
        proof[run]=fails
    receipt=json.loads((base/'a-controls/r0_winner/receipt.json').read_text())
    assert sha((base/'a-controls/r0_winner/action_utils.py').read_bytes())==receipt['module_sha256']
    (results/'checks.json').write_text(json.dumps(proof,indent=2)+'\n')
    print('Receipt checks passed')
