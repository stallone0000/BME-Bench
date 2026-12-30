from pathlib import Path
import json
def results(n, reward=1):
    p=Path(n)
    assert float((p/'reward.txt').read_text())==reward
    return json.loads((p/'results.json').read_text())['cases']
for name in ('nop','standalone_bypass','decoupled_or_static','soft_assignment','strong_competent_baseline'):
    rows=results(name,0)
assert len({x['family'] for x in rows[1:-1] if len(x['errors'])>=2})>=4
for name in ('dev','fresh'):
    cases=results(name+'1')
    repeated=results(name+'2')
    assert cases[1:]==repeated[1:]
    for run in [cases,repeated]:
        assert len(run)==26 and all(x['passed'] for x in run)
        assert run[0]['seconds']<120 and run[0]['peak_bytes']<3*1024**3
    for k,avg,maximum in zip(['material','baseline','paced','peaks','false_accept','miss'],[1.007,.222,.235,.26,1.85,1.55],[2.23,.64,.77,1.07,4.35,4.9]):
        assert cases[-1]['metrics'][k]<=avg*.85,(name,k,'mean')
        assert max(x['metrics'][k] for x in cases[1:-1])<=maximum*.85,(name,k,'max')
print('Control rejection, deterministic results and minimum margins verified')
