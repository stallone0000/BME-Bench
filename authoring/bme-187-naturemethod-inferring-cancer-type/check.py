"""Validate complete receipts before issuing the Round 2 handoff."""
from pathlib import Path
import subprocess,json,re
a=Path(__file__).resolve().parent
r=a/'results'
t=a.parents[1]/'tasks'/a.name
for wd,f in [(t,'task'),(a,'banks'),(a/'a-controls/r1_winner','r1')]:
    subprocess.run(['sha256sum','--quiet','-c',str(r/(f+'.sha256'))],cwd=wd,check=True)
assert (r/'develop.json.gz').read_bytes()==(t/'tests/workloads.json.gz').read_bytes()
assert '2016 prefix likelihoods' in (r/'audit.log').read_text()
assert 'total 568' in (r/'support.log').read_text()
oracles=['dev-A','dev-B','validation-A','validation-B']
controls=['r1_winner','strong_competent_baseline','two_stage','decoupled_or_static','standalone_bypass','nop']
data={}
margins=[]
factors=[]
for name in ['replay',*oracles,*controls]:
    d=json.loads((r/(name+'.json')).read_text())
    log=(r/(name+'.log')).read_text()
    failed=[c['name'] for c in d['cases'] if not c['passed']]
    m=d['metrics']
    z=data[name]=dict(reward=d['reward'],checks=d['counts'],failed=failed,full_seconds=int(log.split('full_seconds ')[-1]),**m)
    assert d['reward']==float(name in oracles or name=='replay'),(name,failed)
    if name=='nop':
        assert 'NotImplementedError' in str(d)
        continue
    assert len(d['cases'])==(37 if name=='replay' else 38)
    z['risks']=[v['risk'] for v in m['regimes'].values()]
    z['failed_regimes']=sum(x>1 for x in z['risks'])
    z['errors']=[v['value'] for v in m['pooled'].values()]
    if name=='replay':
        assert [round(v,5) for v in z['risks'][-3:]]==[.70448,.78391,.77395]
        continue
    if name in oracles:
        z['headroom']=[v['headroom_pct'] for v in m['pooled'].values()]+[v['headroom_pct'] for v in m['regimes'].values()]
        margins.extend(z['headroom'])
        factors.extend([480/m['main_wall_sec'],60/m['repeat_wall_sec'],600/m['total_verify_sec'],600/z['full_seconds']])
        assert 'max_th_diff=0.00e+00, max_prob_diff=0.00e+00' in str(d)
    elif name=='standalone_bypass':
        assert failed==['static_file_prefixes']
    elif name=='r1_winner':
        assert 'both_signature_marginals_1e-5' in failed
    else:
        assert all(x.startswith(('pooled_', 'regime_')) for x in failed),failed
        if name=='strong_competent_baseline':assert z['failed_regimes']>=4
        if name=='two_stage':assert 'pooled_forecast' in failed
for k in ['dev','validation']:
    assert data[k+'-A']['outputs_sha256']==data[k+'-B']['outputs_sha256']
assert data['dev-A']['outputs_sha256']!=data['validation-A']['outputs_sha256']
assert min(margins)>=15 and max(margins)<=24,(min(margins),max(margins))
assert min(factors)>=4
(r/'matrix.json').write_text(json.dumps(data,indent=2)+'\n')
if __name__=='__main__':
    print('Margins',min(margins),max(margins),'min factor',min(factors))
    for k,d in data.items():print(k,d['reward'],d['failed'][:8])
