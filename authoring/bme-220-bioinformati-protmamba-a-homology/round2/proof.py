"""Run with Python 3 after the container runs. Only the standard library is needed."""
import ast, hashlib, json, re, statistics, subprocess
from pathlib import Path
d=Path(__file__).resolve().parent
a=d.parent
root=a.parents[1]
t=root/'tasks'/a.name
names=['dev-1','dev-2','validation-1','validation-2']
controls=['r1_winner','strong_competent_baseline','two_step_mpc','integer_only','decoupled_or_static','standalone_bypass','nop']
def data(name):
    return json.loads((d/name/'results.json').read_text())['cases']
def rows(name):
    return [r for r in data(name) if r['family'].startswith('regime_')]
def case(name,ident):
    return next(r for r in data(name) if r['id']==ident)
def digest(name):
    return [r['archive_sha256'] for r in rows(name)]
def metrics(name):
    return [r['metrics'] for r in rows(name)]
def reward(name):
    return float((d/name/'reward.txt').read_text())
def elapsed(name):
    return case(name,'runtime_budget')['elapsed_sec']
def rss(name):
    return case(name,'resource_rss_budget')['peak_rss_kib']
def failures(name):
    return [r['id'] for r in rows(name) if not r['passed']]
source=(t/'tests/verify_b.py').read_text()
constants={i.targets[0].id:ast.literal_eval(i.value) for i in ast.parse(source).body
           if isinstance(i,ast.Assign) and i.targets[0].id in ['SUITE_CEILINGS','FAMILY_CEILINGS','EXCURSION_LIMIT','RUNTIME_LIMIT_SEC']}
suite=constants['SUITE_CEILINGS']
worst=constants['FAMILY_CEILINGS']
def scores(name):
    values=metrics(name)
    return {k:[statistics.mean(r[k] for r in values),max(r[k] for r in values)] for k in suite}
def peak(name):
    return max(r['max_excursion'] for r in data(name) if 'max_excursion' in r)
def margins(name):
    r={k:[100*(1-x/suite[k]),100*(1-y/worst[k])] for k,(x,y) in scores(name).items()}
    r['excursion']=[100*(1-peak(name)/constants['EXCURSION_LIMIT'])]
    return r
def check():
    subprocess.run(["sha256sum","--quiet","-c","winner.sha256"],cwd=d,check=True)
    subprocess.run(["python3",str(d/"recover.py")],check=True)
    subprocess.run(['sha256sum','--quiet','-c',str(d/'frozen.sha256')],cwd=t,check=True)
    contract=(t/'environment/CONTRACT.md').read_text()
    for k in suite:
        line=next(line for line in contract.splitlines() if line.startswith('| '+k+' |'))
        assert [float(x) for x in line.split('|')[-3:-1]]==[suite[k],worst[k]]
    assert '**1.56**' in contract and constants['EXCURSION_LIMIT']==1.56
    for p in (t/'environment/core').glob('*.py'):
        assert p.read_bytes()==(root/'easy-pool'/(a.name+'__round-1')/'environment/core'/p.name).read_bytes()
    original=next((root/'synth/harbor-jobs/bme-sol-bme-220-bioinformati-pro-r1-a1-1798636362').glob('*/verifier/results.json'))
    assert reward('archived-check')==1
    assert metrics('archived-check')==[r['metrics'] for r in json.loads(original.read_text())['cases'] if 'metrics' in r]
    assert len(metrics('archived-check'))==12
    for f in ['validation','calibration']:
        s=(d/('tests-'+f)/'verify_b.py').read_text()
        assert source.split('def build_12_hidden_regimes')[0]==s.split('def build_12_hidden_regimes')[0] or f=='calibration'
        assert source.split('class HookTracker:')[1]==s.split('class HookTracker:')[1]
    assert (d/'validation.seed').stat().st_mtime_ns>(d/'frozen.sha256').stat().st_mtime_ns
    assert (d/'validation.seed').read_text()!=(d/'calibration.seed').read_text()
    assert len(re.findall(r'^\d+ pass$',(d/'scalar.log').read_text(),re.M))==20
    assert 'port window checks passed' in (d/'scalar.log').read_text()
    assert not set(digest('dev-1')).intersection(digest('validation-1'))
    for name in names+controls:
        records=data(name)
        assert len(records)==42 and len(rows(name))==12
        assert reward(name)==float(all(r['passed'] for r in records))==float(name in names)
        assert all(case(name,k)['passed'] for k in ['runtime_budget','resource_rss_budget','cpu_thread_hygiene','frozen_files_unchanged','clean_import_and_no_stdout'])
        if name!='nop':
            assert len(metrics(name))==12
            for k,(x,y) in scores(name).items():
                record=case(name,'suite_mean_'+k.lower())
                assert abs(record['suite_mean']-x)<1e-12 and record['max_family']==y
                assert record['suite_ceiling']==suite[k] and record['family_ceiling']==worst[k]
        print(name,reward(name),elapsed(name),len(failures(name)), 'failed regimes')
        if name in names:
            assert 4*elapsed(name)<=constants['RUNTIME_LIMIT_SEC']
            assert all(15<=v<=24 for values in margins(name).values() for v in values),margins(name)
            assert len(set(digest(name)))==12
            assert all(r['burst']<=2 for r in rows(name))
    for first,second in zip(names[::2],names[1::2]):
        assert digest(first)==digest(second) and metrics(first)==metrics(second)
        assert [r['max_excursion'] for r in rows(first)]==[r['max_excursion'] for r in rows(second)]
    assert digest('standalone_bypass')==digest('dev-1')
    assert all('tokenizer was not called' in r['detail'] for r in rows('standalone_bypass'))
    assert all(r['burst']>2 and r['metrics']['Preview']>worst['Preview'] and r['metrics']['Full']>worst['Full'] for r in rows('r1_winner'))
    assert all(scores('r1_winner')[k][0]>suite[k] for k in suite)
    assert len(failures('strong_competent_baseline'))>=4
    assert sum(r['metrics']['Switch']>worst['Switch'] for r in rows('strong_competent_baseline'))>=4
    assert len({r['family'] for r in rows('two_step_mpc') if not r['passed']})==4
    assert all(r['burst']<=2 for n in controls[1:-1] for r in rows(n))
    assert scores('integer_only')['Moved'][0]>suite['Moved']
    print('All assertions passed')
if __name__=='__main__': check()
