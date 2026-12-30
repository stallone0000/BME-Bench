import numpy as np
import torch
from acquisition import scanner

# P,L,W, gap probability, slow weight, period, coherence, loading,
# leakage, background, motion, peak, spread, relative center, sigma, fine, loss
RUNS = [
 ('early',20,5,4,.05,.39,10,19,.62,.17,.21,2.9,.78,1.4,0.,.022,.22,''),
 ('late',24,6,6,.07,.38,9,20,.72,.23,.15,3.1,.67,1.8,1.,.023,.21,'dip'),
 ('fast',22,5,5,.06,.25,7,14,.77,.18,.24,2.6,.64,1.3,.45,.024,.22,''),
 ('gaps',23,6,5,.11,.42,10,17,.71,.21,.17,2.8,.72,1.5,.31,.022,.23,'rows'),
 ('leak',21,5,4,.06,.37,9,21,.79,.34,.18,3.2,.58,1.2,.61,.023,.20,''),
 ('drift',24,5,6,.08,.33,9,18,.69,.19,.22,2.9,.76,1.6,.48,.024,.20,'dip'),
 ('sparse',22,6,5,.05,.40,10,18,.76,.16,.23,2.8,.61,1.4,.68,.021,.15,'rows'),
 ('burst',23,5,5,.07,.34,9,16,.68,.22,.19,3.5,.90,1.9,.53,.023,.23,'dip'),
 ('noise',21,6,4,.06,.41,10,19,.75,.15,.16,2.9,.69,1.4,.24,.0272,.24,''),
 ('weak',20,5,5,.08,.36,9,15,.53,.23,.21,2.7,.73,1.2,.59,.022,.21,'rows'),
 ('slow',24,6,6,.04,.46,11,23,.86,.24,.31,2.4,.53,1.,.37,.024,.19,''),
 ('switch',22,5,4,.09,.32,8,17,.66,.18,.20,3.,.81,1.5,.73,.024,.21,'dip')]

def generate(i, encoder):
    name,p,l,w,q,b,period,c,loading,mix,bg,motion,peak,spread,center,sigma,keep,loss=RUNS[i]
    r=np.random.default_rng(918367+101*i)
    k=p-w+1
    n=p*l
    t=np.r_[0,r.choice([1,2,3],n-1,p=[1-q,.75*q,.25*q])].cumsum()
    lag=t[:,None]-t
    def gaussian(scale):
        return np.exp(-.5*(lag/scale)**2)
    kernel=b*gaussian(5)+(1-b)*gaussian(c)*np.cos(2*np.pi*lag/period)+.008*gaussian(1.4)+.0008*np.eye(n)
    u=np.linalg.cholesky(kernel) @ r.standard_normal((n,21))
    groups=u[:,16:20].copy()
    if i in [2,5,7,9,11]:
        groups[:,0]+=.45*u[:,20]
        groups[:,2]+=.45*u[:,20]*np.tanh((t-t[n//2])/ (3 if i==11 else 9))
    x=(loading*groups.repeat(4,1)+np.sqrt(1-loading**2)*u[:,:16])*r.uniform(.6,1.4,16)
    packet=x.reshape(p,l,16)
    def truth(d):
        return torch.from_numpy(np.stack([np.corrcoef(x[j*l:(j+d)*l].T,rowvar=True) for j in range(p-d+1)]))
    short,archive=truth(2),truth(w)
    eye=np.eye(16)
    def stack(mat):
        return torch.from_numpy(np.repeat(mat[None],k,axis=0))
    mixing=stack((1-mix)*eye+mix*r.permutation(eye))
    profiles=r.standard_normal((16,2))
    nuisance=stack(.05*eye+bg/2*profiles@profiles.T)
    v=r.standard_normal(16)
    artifact=stack(motion*np.outer(v,v)/np.mean(v**2))
    clock=1+center*(k-3)
    power=torch.from_numpy(r.uniform(.012,.048,k)+peak*np.exp(-.5*((np.arange(k)-clock)/spread)**2))
    scanner_args=dict(mixing=mixing,nuisance=nuisance,motion=artifact)
    clean=scanner(archive,mixing,nuisance+power[:,None,None]*artifact)
    s=torch.from_numpy(r.choice([-1.,1.],(k,8)).repeat(2,1))
    def observe(a,prob):
        z=a.numpy()+r.normal(0,sigma,a.shape)
        rate=np.full(z.shape,prob)
        if loss=='dip':
            j=int(clock)
            rate[j:j+2]/=1.8
        if loss=='rows':
            rate[:,1::6]=0
        z[r.random(z.shape)>=rate]=np.nan
        return torch.from_numpy(z)
    f,h=encoder(clean*s[:,:,None]*s[:,None,:])
    rec=dict(length=l,width=w,mean=torch.from_numpy(packet.mean(1)),sd=torch.from_numpy(packet.std(1)),
             pilot=torch.from_numpy(packet[:,0]+r.normal(0,.24,(p,16))),pilot_sd=.24,
             kernel=torch.from_numpy(kernel),sigma=sigma,fine=observe(f,keep),coarse=observe(h,.52),**scanner_args)
    return rec,(short,archive,power,encoder(clean))
