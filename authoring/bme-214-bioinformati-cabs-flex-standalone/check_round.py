"""Check the final Docker artifacts against the frozen task and the original Harbor attempt."""
from pathlib import Path
import ast,hashlib,json,subprocess,tempfile
a=Path(__file__).resolve().parent
root=a.parents[1]
task=root/'tasks'/a.name
folder=a/'results-r2'
archive=root/'easy-pool'/(a.name+'__round-1')
winner=a/'a-controls/r1_winner'
trial=root/'synth/harbor-jobs/bme-sol-bme-214-bioinformati-cab-r1-a1-1798629766/bme-214-bioinformati-cabs-flex-s__oqcRNzn'
oracles=['dev','fresh','dev-repeat','fresh-repeat']
controls=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop','tangent_only']

def read(path):
    return json.loads(path.read_text())

def verify_files():
    for line in (folder/'frozen.sha256').read_text().splitlines():
        digest,name=line.split('  ')
        assert hashlib.sha256((task/name).read_bytes()).hexdigest()==digest,name
    seed=(folder/'fresh-seed.txt').read_text().strip()
    assert seed not in ('2843571','966773198')
    for line in (folder/'controls.sha256').read_text().splitlines():
        digest,name=line.split('  ')
        assert hashlib.sha256((a/name).read_bytes()).hexdigest()==digest,name
    for p in (task/'tests').iterdir():
        assert (a/'validation-r2'/p.name).read_bytes()==p.read_bytes().replace(b'SEED = 2843571',b'SEED = '+seed.encode())
    with tempfile.TemporaryDirectory() as tmp:
        for mod in ('cluster.py','trajectory.py'):
            (Path(tmp)/mod).write_bytes((archive/'environment'/mod).read_bytes())
        steps=read(trial/'agent/trajectory.json')['steps']
        for i in (8,10,14):
            cmd=steps[i]['tool_calls'][0]['arguments']['input'].split(chr(96))[1]
            assert cmd+'\n'==(winner/f'edit{i}.sh').read_text()
            edit=cmd.split('OPENBLAS_NUM_THREADS=')[0].split('\npython3 smoke.py')[0]
            subprocess.run(['bash','-e'],input=edit,text=True,cwd=tmp,check=True)
        for mod in ('cluster.py','trajectory.py'):
            assert (Path(tmp)/mod).read_bytes()==(winner/mod).read_bytes()

def result(name):
    path=folder/name
    r=read(path/'results.json')
    assert r['reward']==float((path/'reward.txt').read_text())
    return r

constants={x.targets[0].id:ast.literal_eval(x.value) for x in ast.parse((task/'tests/verify.py').read_text()).body
           if isinstance(x,ast.Assign) and getattr(x.targets[0],'id','').endswith('_LIMITS')}
limits=[constants['REGIME_LIMITS']]*4+[constants['POOLED_LIMITS']]

def metrics(key):
    m=result(key)['metrics']
    return [*m['regimes'].values(),m['pooled']]
def margins(key):
    return [{ax:100*(1-v/limit[ax]) for ax,v in row.items()} for row,limit in zip(metrics(key),limits)]

def check():
    verify_files()
    replay=result('replay')
    assert replay['metrics']==read(trial/'verifier/results.json')['metrics'] and replay['reward']==1.
    assert replay['counts']=={'total':83,'pass':83,'fail':0}
    phy=read(folder/'physics.log')
    assert max(phy.values())<1e-6 and phy['absolute_inventory']<1e-12
    summary={}
    for key in oracles+controls:
        d=result(key)
        failures=[c for c in d['cases'] if not c['passed']]
        assert d['families']['integrity_and_staging']['fail']==0
        assert d['elapsed_sec']<600 and d['counts']['total']==59
        row=summary[key]=dict(reward=d['reward'],seconds=d['elapsed_sec'],rss=d['peak_rss_mib'],counts=d['counts'])
        assert d['reward']==float(key in oracles)
        if key in oracles:
            assert not failures and d['elapsed_sec']<=150
            assert all(c['detail']=='max_abs_diff=0.000e+00' for c in d['cases'] if c['name'].startswith('determinism_'))
            assert d['metrics']==result(key.split('-')[0])['metrics']
            vals=[v for m in margins(key) for v in m.values()]
            assert len(vals)==25
            assert all(c['detail']=='128/128 valid' for c in d['cases'] if c['name']=='all_valid_and_consistent')
            print(key,min(vals),max(vals))
            assert 15<=min(vals)<=max(vals)<=24
            row.update(headroom_pct=[min(vals),max(vals)],sha256=d['metrics']['outputs_sha256'])
        elif key in ('standalone_bypass','nop'):
            assert failures and any('exception' in c['detail'] for c in failures)
            if key=='standalone_bypass': assert 'interface OK' in (folder/key/'run.log').read_text()
        else:
            assert all(c['name'].startswith(('sla_','pooled_')) for c in failures),failures
            row['failed_regimes']={i:[k for k,v in m.items() if v<0] for i,m in enumerate(margins(key)[:4]) if min(m.values())<0}
            row['failed_pooled']=[k for k,v in margins(key)[-1].items() if v<0]
            assert row['failed_pooled']
            if key in ('r1_winner','strong_competent_baseline'):
                assert len(row['failed_regimes'])==4 and len(row['failed_pooled'])==5
                assert 'interface OK' in (folder/key/'run.log').read_text()
                if key=='strong_competent_baseline': assert len(failures)==25
        print(key,row['reward'],row['seconds'],len(row.get('failed_regimes',{})))
    assert summary['dev']['sha256']!=summary['fresh']['sha256']
    (folder/'checks.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary

if __name__=='__main__': check()
