from pathlib import Path
import json
a=Path(__file__).resolve().parents[1]
orig=a.parents[1]/'synth/harbor-jobs/bme-sol-bme-190-npjdigitalme-pre-r1-a1-1798620061/bme-190-npjdigitalme-predict-gbm__eGvDdQn/verifier'
def records(d):
    data=json.loads((d/'results.json').read_text())
    assert float((d/'reward.txt').read_text())==1
    return [c for c in data['cases'] if c['name']!='peak_rss_budget']
x,y=records(orig),records(a/'r2/original')
print('matching records',sum(p==q for p,q in zip(x,y)),'of',len(x))
for p,q in zip(x,y):
    if p!=q:
        print(p,q)
        break
assert x==y
