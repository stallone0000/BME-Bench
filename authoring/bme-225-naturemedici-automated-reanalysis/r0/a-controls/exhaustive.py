"""Cross-check all endpoint laws against direct latent enumeration."""
import sys
sys.path[:0]=['/workspace','/tests']
from workloads import COHORT_SPECS, generate_block
from itertools import combinations,product
from utils import estimate
from math import prod
import numpy as np

def check(c,n):
    sites=c['sites']=c['sites'][:n]
    c['fragments']=[r for r in c['fragments'] if r[1][-1][0]<n]
    pairs=list(combinations(range(n),2))
    m,p=estimate(c,pairs)
    target=np.r_[m,np.ravel(p)]
    total=0
    vals=np.zeros_like(target)
    for z in product(range(2),repeat=n):
        ps={}
        w=1.
        for i,s in enumerate(sites):
            if s['confirmed'] and s['confirmed']!='MF'[z[i]]:
                w=0.
            if s['phase']:
                block,b=s['phase']
                if ps.setdefault(block,z[i]^b)!=z[i]^b:
                    w=0.
        for bad,calls in c['fragments']:
            w*=bad*.5**len(calls)+(1-bad)*.5*sum(prod(1-e if int(z[i]==a)==b else e for i,b,e in calls) for a in range(2))
        if not w: continue
        for new in product(range(2),repeat=n):
            if any(s['confirmed'] and d for d,s in zip(new,sites)): continue
            prior=w*prod(s['dn'] if d else 1-s['dn'] for d,s in zip(new,sites))
            if not prior: continue
            for sharing in product(range(2),repeat=2):
                sib=[int(sharing[b] and not d) for b,d in zip(z,new)]
                weight=prior
                for i,s in enumerate(sites):
                    for (dp,k),present in zip(s['reads'],[not new[i] and z[i]==0,not new[i] and z[i]==1,sib[i]]):
                        rate=s['bias'] if present else s['error']
                        weight*=rate**k*(1-rate)**(dp-k)
                row=list(z)
                for i,j in pairs:
                    trans=z[i]^z[j]
                    row.extend([trans,trans*int(sib[i]*sib[j]==c['affected'])])
                vals+=weight*np.array(row)
                total+=weight
    return max(abs(vals/total-target))
rng=np.random.default_rng(84739)
errors=[check(generate_block(rng,s,i)[0],7) for i,s in enumerate(COHORT_SPECS)]
print('maximum absolute error',max(errors))
assert all(e < 1e-10 for e in errors)
