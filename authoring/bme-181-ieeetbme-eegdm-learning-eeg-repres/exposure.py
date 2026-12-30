"""Collect latent coverage from an unmodified generator in a standalone audit."""
import sys, json
import numpy as np
sys.path[:0] = ['/workspace','/tests']
import regimes
from engine import schedule

def capture(frame,event,arg):
    if event=='return' and frame.f_code is regimes.sample_record.__code__:
        s=frame.f_locals
        bank=s['latched']
        relay=s['polarity']
        missing=s['pattern']==3
        age=s['ages']
        expiry=(s['ra'][:-1]==1)|(s['rb'][:-1]==1)
        changes=np.diff(bank)
        reversed_polarity=np.diff(relay)!=0
        assert bank[0]==0 and np.all(changes>=0)
        assert np.all(~((changes>0)|reversed_polarity)|expiry)
        assert np.array_equal(expiry,age[1:]==0)
        assert missing.any() and np.all(s['views'][missing]==0)
        assert np.max(abs(s['Y'].sum(1)))<1e-10
        row['records']+=1
        row['resets']+=int(expiry.sum())
        row['neural_only']+=int(((s['ra'][:-1]==1)&(s['rb'][:-1]!=1)).sum())
        row['both']+=int(((s['ra'][:-1]==1)&(s['rb'][:-1]==1)).sum())
        row['tripped']+=int(bank[-1])
        row['backup_seconds']+=int(bank.sum())
        row['reversals']+=int(reversed_polarity.sum())
        row['gap_seconds']+=int(missing.sum())
        row['unobserved_reversals']+=int((reversed_polarity&(missing[1:]|missing[:-1])).sum())
        row['unobserved_transfers']+=int(((changes>0)&(missing[1:]|missing[:-1])).sum())
        row['long']+=int((age==4).sum())

process=schedule()
results={}
for seed in map(int,sys.argv[1:]):
    results[str(seed)]={}
    for r,name in enumerate(regimes.REGIME_NAMES):
        rng=np.random.default_rng(seed+1009*r)
        row=dict.fromkeys('records resets neural_only both tripped backup_seconds reversals gap_seconds unobserved_reversals unobserved_transfers long'.split(),0)
        for j in range(48):
            spec,t=regimes.scored(rng,r,j)
            sys.setprofile(capture)
            try:
                regimes.sample_record(rng,spec,process,t)
            finally:
                sys.setprofile(None)
        results[str(seed)][name]=row
print(json.dumps(results,indent=2))
