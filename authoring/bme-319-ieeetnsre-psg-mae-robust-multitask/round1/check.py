"""Validate the archived replay, the final solver and competing controls."""
import hashlib, json
from pathlib import Path
import re
here = Path(__file__).resolve().parent
a = here.parent
root = a.parents[1]
d = root/'tasks'/a.name
job = root/'synth/harbor-jobs/bme-sol-bme-319-ieeetnsre-psg-ma-r0-a1-1798720135/bme-319-ieeetnsre-psg-mae-robust__zVKpygo'

def read(folder):
    r=json.loads((folder/'verifier/results.json').read_text())
    assert float((folder/'verifier/reward.txt').read_text())==r['reward']
    assert r['counts']['total']==17
    assert all(t['status']=='pass' for t in r['cases'] if t['family'].startswith('F0')),folder
    return r

def regimes(r):
    return [t['details'] for t in r['cases'] if t['id'].startswith('R')]

def numerics(r):
    return [r[k] for k in ['pooled','max_regime','total_airflow_pairs','total_airflow_reversals']]+[
        {k:v for k,v in row.items() if k!='elapsed_sec'} for row in regimes(r)]

def limits(r):
    agg=next(t['details'] for t in r['cases'] if t['id'].startswith('pooled'))
    return [agg[k] for k in ['limits_pooled','limits_regime']]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

if __name__=='__main__':
    orig=read(here/'original')
    assert orig['reward']==1 and numerics(orig)==numerics(read(job))
    print('Archived trajectory score parity, all regimes')
    contract=(d/'environment/CONTRACT.md').read_text()
    ceiling=[[float(x) for x in line.split('|')[2:-1]] for line in contract.splitlines()
             if line.startswith(('| Pooled |','| Each regime |'))]
    dev=read(here/'dev')
    assert [list(m.values()) for m in limits(dev)]==ceiling
    for label in ['dev','repeat','validation','validation_repeat','r0_winner','winner_budget',
                  'strong_competent_baseline','sequential_pca','decoupled_or_static','standalone_bypass','nop','dense']:
        r=read(here/label)
        assert limits(r)==limits(dev)
        assert len(regimes(r))==12 and r['batch_size']==120
        failures=sum(any(row[k]>limit for k,limit in limits(r)[1].items()) for row in regimes(r))
        print(label,r['reward'],failures,'quality failures',r['elapsed_sec'],'seconds')
        if label in ['dev','repeat','validation','validation_repeat']:
            wall=re.search(r'real\s+(\d+)m([.\d]+)s',(here/label/'time.log').read_text())
            assert r['reward']==1 and r['elapsed_sec']<=570/4
            assert int(wall[1])*60+float(wall[2])<=570/4
            assert r['total_airflow_pairs']>0 and r['total_airflow_reversals']==0
            assert all(row['budget_ok'] for row in regimes(r))
            for name,cap in zip(['pooled','max_regime'],limits(r)):
                margins=[100*(1-r[name][k]/cap[k]) for k in cap]
                print(name,[round(m,3) for m in margins])
                assert min(margins)>=15 and max(margins)<=24
        else:
            assert r['reward']==0
            if label in ['strong_competent_baseline','winner_budget','decoupled_or_static']:
                assert failures>=4 and all(row['budget_ok'] for row in regimes(r))
            if label=='dense':
                assert failures==0 and all(not row['budget_ok'] for row in regimes(r))
            if label=='r0_winner':
                assert failures==12
    for label in ['dev','validation']:
        assert numerics(read(here/'stress240'/label))==numerics(read(here/'stress240/serial'/label))
    assert numerics(dev)==numerics(read(here/'repeat'))
    assert numerics(read(here/'validation'))==numerics(read(here/'validation_repeat'))
    assert numerics(dev)!=numerics(read(here/'validation'))
    for label in ['validation','validation_repeat']:
        for p in (d/'tests').iterdir():
            hold=here/label/'tests'/p.name
            if p.name=='hidden_generator.py':
                assert re.sub(r'seed=\d+,','seed=?,',p.read_text())==re.sub(r'seed=\d+,','seed=?,',hold.read_text())
                assert len(set(re.findall(r'seed=\d+,',p.read_text()+hold.read_text())))==24
            else:
                assert sha(p)==sha(hold)
    assert sha(here/'validation/tests/hidden_generator.py')==sha(here/'validation_repeat/tests/hidden_generator.py')
    assert numerics(read(here/'standalone_bypass'))==numerics(read(here/'nop'))
    assert (here/'stress240/serial/encoder.inc').read_bytes().split(b'import numpy as np')[1]==(d/'solution/encoder.inc').read_bytes().split(b'import numpy as np')[1]
    for p in d.rglob('*'):
        if p.is_file():
            assert sha(p)==dict((s.split()[1],s.split()[0]) for s in (here/'freeze.sha256').read_text().splitlines())[str(p.relative_to(d))]
    print('All checks passed')
