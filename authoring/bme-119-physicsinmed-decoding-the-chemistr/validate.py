import numpy as np
from workload import generate,design,propagate
from water import S,K,STATE,N,PATHS
from rates import mass_action_rates
assert K.n_reactions==73 and N==15
assert list(PATHS.sum(axis=1))==[3.,2.,1.]
# Electric charge, including the acid/base pairs.
charge=np.array([0,0,1,-1,-1,0,0,-1,0,0,-1,-1,-1,0,0])
assert not (charge@S).any()
diff=[]
for i in range(len(design)):
    p,d=generate(i)
    y=dict(zip(('state','flux','speed'),propagate(p,d,'target')))
    y['dose']=d
    assert 24<=len(y['dose'])<=30
    assert .35<=p['nominal'].min()<=p['nominal'].max()<=2.8
    assert .2<=(y['dose']/p['nominal']).min()<=(y['dose']/p['nominal']).max()<=3
    assert abs(y['dose'].sum()-30.)<1.e-10
    assert 1.e-6<=p['width'].min()<=p['width'].max()<=.6 and p['gap'].min()>=1e-6
    assert abs((p['width']+p['gap']).sum()-500)<1e-10
    assert (np.abs(y['state']@charge - (10**(6-p['ph'])-10**(p['ph']-8)))<5.e-7).all()
    z=dict(zip(('state','flux','speed'),propagate(p,d,'target','Radau')))
    diff.append([np.abs(y[key]-z[key]).max() for key in ('state','flux')]+[abs(np.arcsinh(y['speed'])-np.arcsinh(z['speed'])).max()])
    print(i,'Radau vs hybrid',*diff[-1],flush=True)
print('largest',np.max(diff,axis=0))
assert (np.max(diff,axis=0)<[2e-6,2e-6,2e-4]).all()
