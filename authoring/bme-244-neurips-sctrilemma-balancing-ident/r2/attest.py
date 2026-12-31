from pathlib import Path
import re, json, hashlib, sys
r=Path(__file__).resolve().parent
a=r.parent
v=sys.argv[1]
t=a.parents[1]/'tasks'/a.name
fresh=int((r/v/'seed').read_text())
def sha(data):
    return hashlib.sha256(data).hexdigest()
src=(t/'tests/run_eval.py').read_text()
dev=int(re.search('SEED_MASTER = ([0-9]+)',src).group(1))
assert dev!=fresh
for entry in (r/v/'manifest.sha256').read_text().splitlines():
    digest,filename=entry.split('  ')
    assert sha((t/filename).read_bytes())==digest
metrics=['Identity','State','Context','Expression','Contrast']
regimes=['Pooled','Drift','Ambient','Prevalence','Dropout']
caps={k:{} for k in regimes}
contract=(t/'environment/CONTRACT.md').read_bytes()
for m in metrics:
    row=next(x for x in contract.decode().splitlines() if x.startswith('| '+m+' |'))
    for k,x in zip(regimes,row.strip('|').split('|')[1:],strict=True):
        caps[k][m]=float(x)
winner=sha((a/'a-controls/r1_winner/vae.py').read_bytes())
assert winner==json.loads((a/'a-controls/r1_winner/replay.json').read_text())['sha256']
def load(name):
    d=r/name
    log=(d/'run.log').read_text()
    run=json.loads((d/'results.json').read_text())
    assert run['reward']==float((d/'reward.txt').read_text())
    run['wall']=int(re.search('wall_ms ([0-9]+)',log).group(1))/1000
    assert 'Warning:' not in log
    isfresh='fresh' in name
    seed=fresh if isfresh else dev
    assert f'SEED_MASTER = {seed}\n' in log
    assert sha(src.replace(f'SEED_MASTER = {dev}',f'SEED_MASTER = {seed}').encode())+'  /tests/run_eval.py' in log
    assert sha(contract)+'  CONTRACT.md' in log
    assert sha((t/'tests/test.sh').read_bytes())+'  /tests/test.sh' in log
    starter=(t/'environment/panel/vae.py').read_bytes()
    if name.startswith('oracle'):
        body=(t/'solution/solve.sh').read_bytes().split(b"<<'PY'\n")[1].rsplit(b'PY\n',1)[0]
        assert sha(starter[:20908]+body)+'  panel/vae.py' in log
    elif name.startswith('nop'):
        assert sha(starter)+'  panel/vae.py' in log
    elif not name.startswith('r1_winner'):
        body=(a/'a-controls'/(name.split('-')[0]+'.py')).read_bytes()
        assert sha(starter.split(b'        raise NotImplementedError')[0]+body)+'  panel/vae.py' in log
    if name.startswith('r1_winner'):
        assert winner+'  panel/vae.py' in log
    if name.startswith('nop'):
        assert 'NotImplementedError' in run['abort_reason']
        return run
    assert run['ceilings']==caps
    assert len(run['cohort_scores'])==72
    assert all(c['pass'] for c in run['cases'] if not c['id'].startswith('sla_'))
    assert run['resource_usage']['peak_rss_mib']<=3072
    run['scores']={**run['regime_scores'],'Pooled':run['pooled_scores']}
    run['margins']={k:{m:100*(1-x/caps[k][m]) for m,x in scores.items()} for k,scores in run['scores'].items()}
    run['failures']={k:sum(x<0 for x in row.values()) for k,row in run['margins'].items()}
    assert sum(run['failures'].values())==run['counts']['fail']
    return run
oracle={key:load('oracle-'+v+'-'+key) for key in ['dev','dev2','fresh','fresh2']}
for label in ['dev','fresh']:
    assert oracle[label]['cohort_scores']==oracle[label+'2']['cohort_scores']
margin=[x for run in oracle.values() for row in run['margins'].values() for x in row.values()]
print('headroom range',min(margin),max(margin))
assert min(margin)>=15 and max(margin)<=24
assert all(j['reward']==1 and j['wall']<=140 for j in oracle.values())
wrong={key:load(key+'-'+v) for key in ['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']}
assert all(j['reward']==0 for j in wrong.values())
assert sum(wrong['r1_winner']['failures'].values())==25
assert all(x==1 for x in wrong['standalone_bypass']['failures'].values())
assert all(n>0 for n in wrong['strong_competent_baseline']['failures'].values())
assert wrong['standalone_bypass']['pooled_scores']['Expression']>caps['Pooled']['Expression']
assert 'All metric checks passed' in (r/v/'check.log').read_text()
print('All evidence checks passed')
