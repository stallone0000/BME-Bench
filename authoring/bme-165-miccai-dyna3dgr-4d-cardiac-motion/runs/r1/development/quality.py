import numpy as np,json,sys,generator as g
for run,seed in [('dev1',630455),('calibration2',880604),('fresh1',3055383592)]:
 r=json.load(open('/runs/'+run+'/results.json'))
 scores=[list(c['details']['metrics'].values()) for c in r['cases'] if c['family']=='invariants']
 qs=[]
 for spec in g.SUITE_SPECS:
    spec["seed"]=np.random.SeedSequence([seed,spec['protocol'],spec['variant']])
    c,_=g.generate_sequence(spec,lambda *x:np.zeros(x[0]))
    q=np.sqrt(np.mean(c['valid'].mean((2,3))*np.einsum('ztk,kz->tz',c['mix']**2,(c['profile']**2).sum(-1))))
    qs.append(q)
 print(run,np.round(qs,3))
 z=np.array(scores)*np.array(qs)[:,None]
 groups=np.sqrt(np.mean(z.reshape(4,-1,5)**2,axis=1))
 print(groups,groups.max(0))
