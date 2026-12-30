"""Mechanical release checks. Run from the shared host after verify jobs finish."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

a=Path(__file__).resolve().parent
base=a.parents[1]
task=base/'tasks'/a.name
folder=a/'results-r1'
r0=base/'easy-pool'/(a.name+'__round-0')
winner=a/'a-controls/r0_winner'
old=base/'synth/harbor-jobs/bme-sol-bme-214-bioinformati-cab-r0-a1-1798625697/bme-214-bioinformati-cabs-flex-s__H6tL6Yp/verifier/results.json'

def read(path):
    return json.loads(path.read_text())

def verify_files():
    for line in (folder/'frozen.sha256').read_text().splitlines():
        digest,name=line.split('  ')
        assert hashlib.sha256((task/name).read_bytes()).hexdigest()==digest,name
    seed=(folder/'fresh-seed.txt').read_text().strip()
    assert seed!='380119'
    for p in (task/'tests').iterdir():
        assert (a/'fresh'/p.name).read_bytes()==p.read_bytes().replace(b'SEED = 380119',b'SEED = '+seed.encode())
    with tempfile.TemporaryDirectory() as tmp:
        for mod in ('cluster.py','trajectory.py'):
            (Path(tmp)/mod).write_bytes((r0/'environment'/mod).read_bytes())
        for name in ['edit8.py','edit8b.sh','edit9.py','edit16.py','edit22.py']:
            subprocess.run(['bash' if name.endswith('.sh') else 'python3',winner/name],cwd=tmp,check=True)
        for mod in ('cluster.py','trajectory.py'):
            assert (Path(tmp)/mod).read_bytes()==(winner/mod).read_bytes()

def result(key):
    f=folder/key
    d=read(f/'results.json')
    d['reward']=float((f/'reward.txt').read_text())
    return d

oracles=['dev','fresh','dev-repeat','fresh-repeat','dev-confirm','fresh-confirm']
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop','first_cycle']

def check():
    verify_files()
    replay=result('replay')
    assert replay['quantitative']==read(old)['quantitative'] and replay['reward']==1.
    assert replay['counts']=={'total':377,'pass':377,'fail':0}
    balance,rebuild,derivative=map(float,(folder/'physics.log').read_text().splitlines()[-1].split())
    assert balance<1e-12 and rebuild<1e-12 and derivative<1e-6
    summary={}
    for key in oracles+controls:
        d=result(key)
        q=d['quantitative']
        failures=[c for c in d['cases'] if not c['passed']]
        assert d['families']['integrity_and_boundary']['fail']==0
        assert d['runtime_sec']<600
        row=summary[key]=dict(reward=d['reward'],seconds=d['runtime_sec'],rss=d['peak_rss_mib'],counts=d['counts'])
        assert d['reward']==float(key in oracles)
        if key in oracles:
            assert not failures and d['counts']['pass']==1116
            assert d['runtime_sec']<=150
            assert all(c['detail']=='max_diff=0.000e+00' for c in d['cases'] if c['id'].startswith('determinism_'))
            assert q==result(key.split('-')[0])['quantitative']
            margins=[100*(1-v/q['limits_'+agg][axis]) for agg in ('pooled','worst') for axis,v in q[agg].items()]
            individual=[100*(1-v/q['limits_worst'][axis]) for reg in q['regimes'].values() for axis,v in reg.items()]
            assert 15<=min(margins)<=max(margins)<=24
            assert 15<=min(individual)<=max(individual)<=28
            row.update(binding_pct=[min(margins),max(margins)],individual_pct=[min(individual),max(individual)])
        elif key in ('standalone_bypass','nop'):
            assert failures and any('exception' in c['detail'] for c in failures)
            if key=='standalone_bypass': assert 'interface OK' in (folder/key/'run.log').read_text()
        else:
            assert d['counts']['total']==1116 and failures
            assert all(c['id'].startswith('sla_') or (key=='r0_winner' and c['id'].endswith('_inventory')) for c in failures)
            row['inventory_fails']=sum(c['id'].endswith('_inventory') for c in failures)
            row['failed_regimes']={r:[axis for axis,v in values.items() if v>q['limits_worst'][axis]] for r,values in q['regimes'].items()}
            row['failed_regimes']={r:v for r,v in row['failed_regimes'].items() if v}
            row['failed_pooled']=[axis for axis,v in q['pooled'].items() if v>q['limits_pooled'][axis]]
            assert row['failed_pooled']
            if key=='strong_competent_baseline': assert len(row['failed_regimes'])>=4
            if key=='r0_winner': assert len(row['failed_pooled'])==5 and row['inventory_fails']>=512
        print(key,row['reward'],row['seconds'],len(row.get('failed_regimes',{})))
    (folder/'checks.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary

if __name__=='__main__': check()
