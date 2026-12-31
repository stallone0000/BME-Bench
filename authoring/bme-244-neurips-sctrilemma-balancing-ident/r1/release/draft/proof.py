"""Recheck Docker evidence and all score gates independent of rounded logs."""
from pathlib import Path
import json, hashlib, re, statistics
here = Path(__file__).resolve().parent
task = here.parents[2]/'tasks'/here.parent.name
metrics = 'Identity State Context Expression Contrast'.split()
def digest(data):
    return hashlib.sha256(data).hexdigest()
def result(label, seed=None):
    folder=here/label
    d=json.loads((folder/'results.json').read_text())
    logs=(folder/'run.log').read_text()
    assert float((folder/'reward.txt').read_text())==d['reward']
    if label.startswith('r0_winner'):
        assert digest((here.parent/'a-controls/r0_winner/vae.py').read_bytes()) in logs
    if label.endswith('-archived'):
        assert d['reward']==1
        return d
    code=(task/'tests/run_eval.py').read_bytes()
    if seed is not None:
        code=re.sub(b'(?m)^SEED = [0-9]+',f'SEED = {seed}'.encode(),code)
    assert digest(code) in logs,label
    if label.startswith(('standalone_bypass','nop')):
        assert not d['reward'] and 'NotImplementedError' in d['cases'][-1]['detail']
        return d
    assert len(d['regimes'])==4 and len(d['cases'])==15
    assert all(c['passed'] for c in d['cases'] if not c['name'].startswith(('pooled_','R')))
    for k in d['regimes']:
        c,=[v for v in d['cases'] if v['name']==k+'_ceiling_sla']
        assert len(c['metrics']['per_seed'])==8
        for m in metrics:
            assert abs(statistics.mean(v[m] for v in c['metrics']['per_seed'])-d['regimes'][k][m])<1e-12
    for m in metrics:
        assert abs(statistics.mean(v[m] for v in d['regimes'].values())-d['pooled'][m])<1e-12
    return d
def margins(d):
    return {k:[100*(1-v[m]/d['ceilings']['pooled' if k=='pooled' else 'drift' if k=='R01' else 'regime'][m]) for m in metrics] for k,v in dict(**d['regimes'],pooled=d['pooled']).items()}
def oracle(label,seed=None):
    d=result(label,seed)
    assert d['reward']==1 and d['counts']['pass']==15 and d['resource_usage']['elapsed_sec']<=140
    head=margins(d)
    for k,row in head.items():
        print(label,k,' '.join('%.2f'%v for v in row))
    print('binding',list(map(min,zip(*list(head.values())[:-1]))))
    return d
def control(name):
    d=result(name+'-final')
    assert d['reward']==0
    if 'pooled' in d:
        head=margins(d)
        failed=[k for k,v in head.items() if k!='pooled' and min(v)<0]
        assert min(head['pooled'])<0
        if name in ('r0_winner','strong_competent_baseline'): assert len(failed)>=4
        print(name,failed,head['pooled'])
    return d
if __name__=='__main__':
    seed=int((here/'validation-seed').read_text())
    doc=(task/'environment/CONTRACT.md').read_text()
    archived=result('r0_winner-archived')
    record,=(here.parents[2]/'synth/harbor-jobs/bme-sol-bme-244-neurips-sctrilem-r0-a1-1798643109').glob('*/verifier/results.json')
    old=json.loads(record.read_text())
    assert old['pooled']==archived['pooled'] and old['regimes']==archived['regimes']
    print('Archived replay matches all original regime and pooled scores')
    for label,s in [('dev',None),('validation',seed)]:
        d=oracle('oracle-'+label,s)
        pre=json.loads((here/'prelock'/('oracle-'+label)/'results.json').read_text())
        assert pre['reward']==1.0
        initial=json.loads((here/'initial_fit'/('oracle-'+label)/'results.json').read_text())
        assert pre['pooled']==initial['pooled'] and pre['regimes']==initial['regimes']
        assert pre['ceilings']['regime']==d['ceilings']['regime']
        assert pre['ceilings']['pooled']==d['ceilings']['pooled']
        for m in metrics:
            assert d['ceilings']['drift'][m]<=d['ceilings']['regime'][m]
            assert f"| {m} | {d['ceilings']['pooled'][m]} | {d['ceilings']['drift'][m]} | {d['ceilings']['regime'][m]} |" in doc
        h=margins(d)
        binding=h.pop('pooled')+list(map(min,zip(*h.values())))
        assert min(binding)>=15 and max(binding)<=24 and max(max(row) for row in h.values())<=28
        log=(here/('oracle-'+label)/'run.log').read_text()
        assert int(re.search(r'wall (\d+)',log)[1])<=140
        other=oracle('oracle-'+label+'2',s)
        assert other['cases'][:-1]==d['cases'][:-1]
        for key in ['regimes','pooled']:
            assert other[key]==d[key],key
    extra=oracle('oracle-holdout',int((here/'holdout-seed').read_text()))
    print('Post-lock holdout',extra['counts'])
    fresh=oracle('oracle-fresh',int((here/'fresh-seed').read_text()))
    print('New seed after estimator change',fresh['counts'])
    for name in ('r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop'):
        control(name)
    ablation=result('no_memory-final')
    assert len(ablation['regimes'])==4
    print('Supplementary ablation reward',ablation['reward'])
    print('All mandatory gates passed')
