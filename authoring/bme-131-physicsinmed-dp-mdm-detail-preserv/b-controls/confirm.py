from pathlib import Path
import json
from datetime import datetime
b=Path(__file__).resolve().parent
task=b.parent.name
def read(p): return json.loads(p.read_text())
def scores(r):
    return [{k:v for k,v in c.items() if k!='peak_KiB'} for c in r['cases']]
checksums=set()
for agent,expected in [('oracle',1),('nop',0)]:
    d=Path('synth/b-verify-jobs',task+'-'+agent)
    assert read(d/'lock.json')['harbor']['version']=='0.28.0'
    stats=read(d/'result.json')['stats']
    assert stats['n_completed_trials']==1 and stats['n_errored_trials']==0
    path,=d.glob('*/result.json')
    trial=read(path)
    checksums.add(trial['task_checksum'])
    assert trial['exception_info'] is None
    v=trial['verifier']
    sec=(datetime.fromisoformat(v['finished_at'])-datetime.fromisoformat(v['started_at'])).total_seconds()
    log=path.parent/'verifier'
    assert float((log/'reward.txt').read_text())==expected==trial['verifier_result']['rewards']['reward']
    r=read(log/'results.json')
    assert r['counts']['pass']==(20 if expected else 1)
    old=next(b.glob('pre-deadline.*/'+d.name+'/*/verifier/results.json'))
    assert scores(read(old))==scores(r)
    print(agent,sec,'seconds, all scores identical to previous receipts')
    if expected:
        assert 4*sec<=600 and scores(read(b/'offline-oracle.json'))==scores(r)
        print('timeout multiple',600/sec)
        rows=[c['metrics'] for c in r['cases'] if c['family'] not in ['aggregate','repeat']]
        for vals,limits in [(r['cases'][-1]['metrics'],[.00385,.0164,.0156,.0048,.000435,.0122]),
                            ({k:max(x[k] for x in rows) for k in rows[0]},[.00531,.0237,.0214,.00672,.000755,.0221,1.12])]:
            assert len(vals)==len(limits)
            assert min(1-x/y for x,y in zip(vals.values(),limits))>=.15
assert len(checksums)==1
print('task checksum',checksums.pop())
