"""Recalculate final gates from archived pre-freeze raw errors, without re-fitting."""
import json,numpy as np
from pathlib import Path
import generator as gen
from grader import MEAN_CEILINGS,WORST_CEILINGS
for run,root in [('calibration',630455),('calibration2',880604),('initial/fresh1',3055383592),('profile/fresh1',3529009634)]:
    casefile=Path('/runs')/run/'results.json'
    rows=json.loads(casefile.read_text())['cases']
    by_name={r['name']:r['details'] for r in rows if r['family']=='invariants'}
    scores=[]
    factors=[]
    for spec in gen.SUITE_SPECS:
        seed=np.random.SeedSequence([root,spec['protocol'],spec['variant']])
        case,_=gen.generate_sequence(dict(spec,seed=seed),lambda *x:np.zeros(x[0]))
        scores.append(list(by_name[spec['name']]['metrics'].values()))
        energy=np.einsum('ztk,kz->tz',case['mix']**2,np.sum(case['profile']**2,axis=-1))
        factors.append(np.sqrt(np.mean(case['valid']*energy[:,:,None,None])))
    scores=np.array(scores)
    regime=((scores*np.array(factors)[:,None])**2).reshape(4,3,5).mean(axis=1)**.5
    m=100*(1-np.r_[scores.mean(axis=0)/MEAN_CEILINGS,regime.max(0)/WORST_CEILINGS])
    print(root,'pooled',m[:5].round(2),'worst',m[5:].round(2),'range',min(m),max(m))
