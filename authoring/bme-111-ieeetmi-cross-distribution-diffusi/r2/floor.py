from scans import *
from sampler import Sampler
p=Sampler()
q,X,*_=next(examination(0,0))
def stats(z):
 e=(z-X)[:,q['mask']]
 def rms(x):return round(1000*np.mean(x*x)**.5,4)
 return rms(e),rms(e[1]-e[0]),rms(e*(X[:,q['mask']]==0))
for token in [0,1]:
 for u in [0.,.75,1.5]:
    def prior(z,s):return p.advance(z,q['mask'],s,token,u)
    z=X
    for i in range(5):
        y=prior(z,3)
        print(token,u,i,stats(y))
        z=np.maximum(0,z+X-y)
    D=[prior(X,s)-X for s in range(4)]
    a=np.stack([v.ravel() for v in D[:3]],1)
    coef=np.linalg.lstsq(a,D[3].ravel(),rcond=None)[0]
    print(coef,stats(prior(np.maximum(0,X-(a@coef).reshape(X.shape)),3)))
