import json
from pathlib import Path
from statistics import mean
r=Path('runs/r1')
out=r/'verified'
for label in ['dev','fresh']:
    d=json.load(open(r/'release'/(label+'1.json')))
    f=json.load(open(out/(label+'1.json')))
    assert d['regime_metrics']==f['regime_metrics']
    assert d['pooled_metrics']==f['pooled_metrics']
    assert d['pooled_limits']==f['pooled_limits']
    assert d['regime_limits']|{'rotation_deg':.35} == f['regime_limits']
    assert d['regime_limits']['rotation_deg']==.358
    print(label,'pre-tightening results exactly reproduced')
for name in ('strong_competent_baseline','r0_winner','uniform_exposure'):
    d=json.load(open(out/(name+'.json')))
    print(name)
    for k,v in d['pooled_limits'].items():
        x=[row[k] for row in d['regime_metrics'].values()]
        print(k,'min',min(x),'max',max(x),'lower bound',sum(x)/6,'vs',v)
