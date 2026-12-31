"""Re-evaluate the last, strictly stronger Brier limit from full-precision Docker evidence."""
import hashlib,json,re
from pathlib import Path
import verify as v
r=Path('/evidence')
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
src=Path('/tests/verify.py').read_text()
assert src.count('0.0618')==1
for name in ['graph.py','reranker.py','smoke.py','Dockerfile','LICENSE']:
    p='environment/'+name
    assert digest(Path('/task')/p) in (r/'final-a/task.sha256').read_text()
assert (r/'final-a/CONTRACT.md').read_text().replace('0.0622','0.0618')==Path('/workspace/CONTRACT.md').read_text()
assert digest(Path('/task/solution/solve.sh')) in (r/'final-a/task.sha256').read_text()
result={}
for name in ('r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop','no_affinity'):
    p=r/'final-a'/name
    assert (p/'suite/verify.py').read_text().replace('0.0622','0.0618')==src
    assert digest(p/'suite/test.sh')==digest(Path('/tests/test.sh'))
    for f in (Path('/controls')/name).iterdir():
        assert digest(f) in (p/'sources.sha256').read_text()
    if name=='r0_winner':
        assert digest(Path('/controls/r0_winner/reranker.py')) in (p/'run.log').read_text()
    d=json.loads((p/'results.json').read_text())
    assert d['reward']==float((p/'reward.txt').read_text())==0
    assert d['summary']['total_charts_evaluated']==6144
    assert all(reg['invariant_ok'] for reg in d['summary']['regimes'].values())
    raw={c['name']:c['raw'] for c in d['cases'] if 'raw' in c}
    assert len(raw)==12
    assert all(c['passed'] for c in d['cases'] if c['family'] in ('integration_and_anti_bypass','determinism_and_statelessness','edge_and_boundary_invariants','resource_budget'))
    failed={n:[k for k,x in row.items() if x>v.WORST_GATES[k]] for n,row in raw.items()}
    worst={k:max(row[k] for row in raw.values()) for k in v.WORST_GATES}
    assert worst==d['summary']['worst_regime']
    pooled=d['summary']['pooled']
    failed_pooled=[k for k,x in pooled.items() if x>v.POOLED_GATES[k]]
    reward=float(not failed_pooled and not any(failed.values()))
    assert reward==0.0 and failed_pooled
    result[name]=dict(reward=reward,raw_evidence_sha256=digest(p/'results.json'),
                      failed_pooled=failed_pooled,failed_by_regime=failed,
                      failed_regimes=sum(map(bool,failed.values())),pooled=pooled,worst=worst)
assert result['strong_competent_baseline']['failed_regimes']>=4
assert result['r0_winner']['failed_regimes']==12
print(json.dumps(result,indent=2))
