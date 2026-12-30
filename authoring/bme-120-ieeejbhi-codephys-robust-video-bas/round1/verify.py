"""Audit pooled and worst-run reductions, determinism, coverage and timing."""
import json,sys,math,re
from pathlib import Path
base=Path(__file__).resolve().parents[1]
ctrl=base/'a-controls'
task=base.parents[1]/'tasks'/base.name
contract=(task/'environment/CONTRACT.md').read_text()
limits=[tuple(map(float,match)) for match in re.findall(r'\| (0\.\d+) \| (0\.\d+) \|',contract)]
assert len(limits)==6
axes=['wave','slope','rate','tokens','map','field']
margins = []
def audit(name,label):
    src=ctrl/name/label
    r=json.loads((src/'results.json').read_text())
    records={c['name']:c for c in r['cases']}
    assert r['stats']['clips_scored']==108 and len(records)==r['counts']['total']==83
    assert all(c['pass'] for c in r['cases'] if c['family'] in ('integration','interface'))
    assert (src/'reward.txt').read_text().strip()==('1.0' if name=='oracle' else '0.0')
    families=sorted(set(r['families'])-{'integration','interface','pooled'})
    assert len(families)==6
    worst=[0.]*6
    all_values=[[] for i in axes]
    failed=set()
    for family in families:
        z=[records[f'{family}/{b}/physical']['epochs'] for b in range(6)]
        for j,a in enumerate(axes):
            v=[[row[j] for row in run] for run in z]
            all_values[j].extend(x for run in v for x in run)
            cohort=sum(map(sum,v))/18
            runs=[sum(row)/3 for row in v]
            stages=[sum(column)/6 for column in zip(*v)]
            score=(max(runs+stages)+2*cohort)/3
            c=records[family+'/'+a]
            assert abs(c['value']-score)<1e-9 and c['ceiling']==limits[j][1] and c['pass']==(score<=limits[j][1])
            if not c['pass']: failed.add(family)
            worst[j]=max(worst[j],score)
    avg=[sum(v)/108 for v in all_values]
    for j,a in enumerate(axes):
        c=records['pooled/'+a]
        assert abs(c['value']-avg[j])<1e-9 and c['ceiling']==limits[j][0] and c['pass']==(avg[j]<=limits[j][0])
    if name=='strong_competent_baseline': assert len(failed)>=4
    assert r['counts']['fail']==sum(not x['pass'] for x in records.values())
    sec=float(re.search(r'verifier_nanoseconds (\d+)', (src/'run.log').read_text())[1])*1e-9
    print(name,label,r['counts'],r['stats'],sec,sorted(failed))
    if name=='oracle':
        assert r['counts']['fail']==0 and r['stats']['worker_sec']<125 and sec<150
        sweep=[]
        for k,row in enumerate([avg,worst]):
            for j,val in enumerate(row):
                h=100*(1-val/limits[j][k])
                print(k,axes[j],val,limits[j][k],h)
                assert 15<=h<=28
                sweep.append(h)
        margins.append(sweep)
    return records,r['stats']['output_sha256']

if __name__=='__main__':
    for label in ['dev','fresh','unseen','postfreeze','holdout','qualification','independent','blind']:
        assert audit('oracle',label)==audit('oracle',label+'-repeat')
    # Each limit binds at the largest error on that axis. Also keep every
    # sweep's own pooled and worst-regime margins above 15 and below 28.
    tightest = [min(series) for series in zip(*margins)]
    print('Tightest margins by axis',tightest)
    assert len(tightest)==12 and all(15<=h<=24 for h in tightest)
    assert all(15<=h<=24 for h in margins[0])
    for name in ['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop','shared_recovery']:
        audit(name,'dev')
