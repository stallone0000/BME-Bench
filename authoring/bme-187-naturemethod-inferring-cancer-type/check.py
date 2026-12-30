"""Check the final Docker receipts against both the functional and authoring gates."""
from pathlib import Path
import json,re,subprocess
here=Path(__file__).resolve().parent
root=here.parents[1]/'tasks'/here.name
results=here/'results'
subprocess.run(['sha256sum','--quiet','-c',str(results/'task.sha256')],cwd=root,check=True)
subprocess.run(['sha256sum','--quiet','-c',str(results/'r0-source.sha256')],cwd=here,check=True)
assert (results/'train.py').read_bytes()==(root/'tests/bank.py').read_bytes()
assert '120 prefix likelihoods' in (results/'independent.log').read_text()
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','two_stage','standalone_bypass','nop']
oracles=['dev-A','dev-B','validation-A','validation-B']
def analyze(name):
    label='final-'+name if name not in ('replay','standalone_bypass','two_stage') else name
    data=json.loads((results/(label+'.json')).read_text())
    log=(results/(label+'.log')).read_text()
    times=re.search(r'real\s+(\d+)m([\d.]+)s',log)
    elapsed=60*int(times[1])+float(times[2])
    cases=data['cases']
    checks={c['name']:c for c in cases}
    def detail(n):
        return checks[n]['detail']
    assert 'grader_crash' not in data['families']
    d=dict(label=label,reward=data['reward'],passed=data['counts']['pass'],total=len(cases),time=elapsed,
           full=int(log.split('full_seconds ')[-1]),failed=[c['name'] for c in cases if not c['passed']])
    if name=='replay':
        assert data['reward']==1.0 and len(cases)==32
        assert detail('pooled_sla_and_max_risk')['pooled_errors']==[.037485,.020838,.011717,.019364]
        assert detail('pooled_sla_and_max_risk')['max_cohort_risk']==0.536166
        return d
    assert data['reward']==float(name in oracles)
    if name=='nop':
        assert not checks['candidate_execution_clean']['passed']
        return d
    assert checks['candidate_execution_clean']['passed'] and len(cases)==57
    assert data['families']['F7_direct_temporal_recurrence_audits']['pass']==8
    co=[c['detail'] for c in cases if 'errors_5' in c['detail']]
    assert len(co)==30
    risk=[c['detail']['risk'] for c in cases if c['name']=='regime_ceiling']
    assert len(risk)==6
    pooled=[sum(c['errors_5'][j] for c in co)/30 for j in range(5)]
    assert [round(v,6) for v in pooled]==detail('pooled_sla_and_max_risk')['pooled_errors']
    margin=[100*(1-x/y) for x,y in zip(pooled,[.142,.0915,.135,.113,.0915])]+[100*(1-r) for r in risk]
    sizes=sum([c['sizes'] for c in co],[])
    d.update(risks=risk,risk_fail=sum(x>1 for x in risk),pooled=pooled,margins=margin,
             patients=len(sizes),rows=sum(sizes),min_rows=min(sizes),max_rows=max(sizes),over12=sum(n>12 for n in sizes),
             histories=sum(c['histories'] for c in co),max_theta_error=max(c['theta_err'] for c in co),
             max_mass_gap=max(c['max_mass_gap'] for c in co),mass_failures=sum(c['mass_failures'] for c in co),
             sha=detail('final_integrity')['output_sha256'],worker=detail('runtime_budget_480s')['wall_sec'],
             peak=detail('memory_budget_3gib')['peak_rss_self_mib'],size=detail('compact_json_size_limit')['bytes'])
    assert d['patients']==720 and d['max_theta_error']<=1e-4
    if name in oracles:
        assert all(15<=v<=24 for v in margin)
        assert d['worker']<=120 and elapsed<=150 and d['full']<=150
    if name=='r0_winner':
        assert all(x<0 for x in margin) and d['mass_failures']==720
    else:
        assert not d['mass_failures']
    if name in ('r0_winner','strong_competent_baseline','decoupled_or_static','two_stage'):
        assert checks['immutable_sha256_prefixes']['passed'] and checks['final_integrity']['passed']
    if name=='strong_competent_baseline':
        assert d['risk_fail']>=4
    if name=='decoupled_or_static':
        assert d['risk_fail']==6
    if name=='standalone_bypass':
        assert set(d['failed'])=={'immutable_sha256_prefixes','final_integrity'}
    if name=='two_stage':
        assert d['pooled'][2]>.135
    return d
if __name__=='__main__':
    receipts={k:analyze(k) for k in ['replay']+oracles+controls}
    for kind in ['dev','validation']:
        a,b=[receipts[kind+'-'+i] for i in 'AB']
        assert a['sha']==b['sha'] and a['margins']==b['margins']
    (results/'matrix.json').write_text(json.dumps(receipts,indent=2)+'\n')
    for key,d in receipts.items():
        print(key,d['reward'],d['time'],d.get('risk_fail'),d.get('sha','')[:12])
