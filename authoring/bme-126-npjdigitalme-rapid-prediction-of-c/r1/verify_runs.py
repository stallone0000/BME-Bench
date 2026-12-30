import json,re
from pathlib import Path
from collections import Counter

axes = ('conduction','recovery','timing','deflections')
labels = ['devFinal','dev2','freshFinal','fresh2']
controls = ['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
results = {}
for name in labels+controls:
    path = Path(name)
    data = json.loads((path/'results.json').read_text())
    assert data['counts']['total']==46
    reward = float((path/'reward.txt').read_text())
    assert reward==float(name in labels)
    seconds = float(re.search(r'total_seconds ([\d.]+)',(path/'run.log').read_text())[1])
    cases = data['cases']
    result = results[name] = cases[1:]
    graded = [x for x in result if x['name'].isdigit() and 'metrics' in x]
    fails = [x for x in graded if not x['passed']]
    print(name, data['counts'], reward, seconds, len(graded), len(fails),
          sorted(set(x['family'] for x in fails)),Counter(e for x in fails for e in x['errors']))
    if name in controls[:3]:
        assert len(graded)==40 and cases[0]['passed']
        assert len(set(x['family'] for x in fails))==4
    if name in labels:
        assert data['counts']['pass']==46 and seconds<150 and cases[0]['seconds']<135
        for kind,caps in [('mean',[.98,.132,.48,3.4]),('worst',[2.4,.245,.61,4.9])]:
            for axis,cap in zip(axes,caps):
                v=max(x['metrics'][axis] for x in result if x['name']==kind)
                pct=100*(1-v/cap)
                print(kind,axis,round(v,6),round(pct,3))
                assert 15<=pct<=24
        pct = 100*(1-result[-1]["gain"]/1.43)
        print("pooled gain",result[-1]["gain"],pct)
        assert 15<=pct<=24
        print('max regret',max(x['regret'] for x in graded))
assert results['devFinal']==results['dev2']
assert results['freshFinal']==results['fresh2']
legacy = json.load(open('legacy/results.json'))
original = json.load(open('legacy/original.json'))
assert legacy['cases'][1:]==original['cases'][1:]
assert legacy['counts']==original['counts']==dict(total=26,**{'pass':26},fail=0)
print('Legacy reproduction and both repeat checks passed')
