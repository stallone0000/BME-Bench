import os,time
import numpy as np
from phantom import cases
from measure import score
from bilateral import Bilateral
from planning import fields,bits
start=time.time()
result=[]
for r,c in cases(int(os.getenv('SEED',83)),int(os.getenv('REP',4))):
    p,m=Bilateral.assess(c)
    f,w=Bilateral.plan(c,p,m)
    v,_=score(c,p,m,f,w)
    k=bits[fields(c,m)].sum(1).min()
    result.append([r,k,bits[f].sum(),*v,v[-1]/c['tau']])
    if r==0 and len(result)==1: print('first',result[0],flush=True)
a=np.array(result)
np.set_printoptions(precision=5,suppress=True)
for r in range(12):print(a[a[:,0]==r].mean(0))
print('all',a.mean(0),time.time()-start)
np.savetxt('/out/'+os.getenv('NAME','dev'),a)
