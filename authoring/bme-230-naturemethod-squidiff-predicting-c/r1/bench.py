import sys,time
sys.path.insert(0,'/tests')
from workloads import *
from posterior import distribution
m,c=load_reference_model()
b,x=generate_regime(m,c,estimate_center(m),regime_specs()[0],4)
sys.path.insert(0,'/workspace')
import engine
m,c=engine.load()
t=time.time()
p,h=c.resolve(x,b)
print('solve',time.time()-t,flush=True)
t=time.time()
q,k=distribution(b,x)
print('truth',time.time()-t,np.max(abs(p-q)),np.max(abs(h-k)),p[...,1].sum((1,2,3)),b['meter'][:,-1])
exec(open('smoke.py').read().replace('assert x.shape','print(x.shape,shape,x.min(),x.max()); assert x.shape'))
