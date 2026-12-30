"""Run parameters in retained packet order."""
import numpy as np
import torch
from acquisition import scanner
from models import Encoder

# seed, P,L,W, gap frequency, slow fraction, period, coherence, loading,
# leakage, floor profile weight, motion weight, peak, spread, relative center,
# noise, fine retention, loss, intersystem coefficient
RUNS = {
    'early_motion': (6831,20,5,4,.04,.28,9,20,.64,.12,.16,3.5,.90,1,0,.021,.24,'base',0),
    'late_motion': (5729,22,5,5,.05,.34,10,22,.72,.17,.21,3.3,.85,1.6,1,.022,.23,'base',.18),
    'drift': (9023,23,5,4,.06,.38,9,19,.76,.34,.24,3.4,.61,1.3,.4,.021,.24,'base',.2),
    'gaps': (5106,24,5,4,.11,.27,10,23,.77,.1,.14,3.2,.64,1.2,.6,.0204,.23,'base',0),
    'short_period': (4371,21,5,5,.04,.24,7,21,.79,.09,.19,3.5,.69,1.4,.31,.0204,.24,'base',.16),
    'background': (1338,22,6,4,.05,.46,11,18,.73,.11,.31,2.9,.53,1.5,.52,.021,.23,'base',0),
    'sparse': (2764,23,5,4,.07,.33,10,20,.75,.09,.12,3.2,.6,1.2,.7,.021,.15,'base',.22),
    'row_loss': (8241,24,5,5,.06,.31,10,21,.8,.13,.16,3.1,.65,1.3,.45,.0204,.24,'rows',0),
    'dropout': (7153,21,5,4,.05,.32,9,18,.72,.1,.18,3.4,.81,1.9,.5,.021,.23,'dip',.2),
    'noisy': (1708,22,5,4,.06,.36,10,19,.75,.08,.17,3.3,.7,1.5,.29,.0272,.24,'base',0),
    'long': (6394,24,6,6,.04,.35,11,23,.81,.08,.15,3.5,.59,1.1,.64,.0204,.24,'base',.15),
    'switch': (3417,23,5,6,.05,.38,10,22,.84,.09,.14,3.2,.71,1.3,.39,.0204,.24,'base',.32),
}

def pearson(x,d):
    y=x.unfold(0,d,1).transpose(1,2).flatten(2)
    y=y-y.mean(-1,keepdim=True)
    y=y/y.norm(dim=-1,keepdim=True)
    return y@y.mT

def generate(name):
    seed,p,l,w,q,a,period,c,b,leak,bg,m,peak,spread,pos,sigma,keep,loss,cross=RUNS[name]
    g=np.random.default_rng(seed)
    normal=g.standard_normal
    k=p-w+1
    t=np.r_[0,g.choice([1,2,3],p*l-1,p=[1-q,.75*q,.25*q]).cumsum()]
    lag=t[:,None]-t
    def gauss(scale):
        return np.exp(-.5*(lag/scale)**2)
    kernel=a*gauss(5)+(1-a)*gauss(c)*np.cos(2*np.pi*lag/period)+.008*gauss(1.4)+.0008*np.eye(p*l)
    z=np.linalg.cholesky(kernel)@normal((p*l,21))
    loading=np.clip(g.uniform(b-.06,b+.06,16),.53,.86)
    common=z[:,16:20].copy()
    common[:,0]+=cross*z[:,20]
    common[:,1]+=cross*z[:,20]*np.tanh((t-t[len(t)//2])/7)
    x=(z[:,:16]*np.sqrt(1-loading**2)+common.repeat(4,1)*loading)*g.uniform(.6,1.4,16)
    x=x.reshape(p,l,16)
    eye=np.eye(16)
    u=np.arange(k)
    f=leak*(.8+.2*np.cos(2*np.pi*u/k))[:,None,None]
    mixing=(1-f)*eye+f*g.permutation(eye)
    v=normal((16,2))
    nuisance=np.tile(.05*eye+.5*bg*v@v.T,(k,1,1))
    r=normal(16)
    motion=np.tile(m*np.outer(r,r)/np.mean(r*r),(k,1,1))
    center=1+pos*(k-3)
    power=g.uniform(.012,.048,k)+peak*np.exp(-.5*((u-center)/spread)**2)
    rec=dict(length=l,width=w,mean=x.mean(1),sd=x.std(1),pilot=x[:,0]+.24*normal((p,16)),
             pilot_sd=.24,kernel=kernel,mixing=mixing,nuisance=nuisance,motion=motion,sigma=sigma)
    x=torch.from_numpy(x)
    clean=pearson(x,w)
    power=torch.from_numpy(power)
    rec={key:torch.from_numpy(val) if isinstance(val,np.ndarray) else val for key,val in rec.items()}
    enc=Encoder().eval()
    canonical=scanner(clean,rec['mixing'],rec['nuisance']+power[:,None,None]*rec['motion'])
    s=torch.from_numpy(g.choice([-1.,1.],(k,8)).repeat(2,1))
    oriented=enc(canonical*s[:,:,None]*s[:,None,:])
    for key,arr,prob in zip(('fine','coarse'),oriented,(keep,.52)):
        noisy=arr.numpy()+sigma*normal(arr.shape)
        rate=np.full(arr.shape,prob)
        if loss=='dip':
            rate[int(center):int(center)+2]/=1.8
        if loss=='rows':
            rate[:,3::7]=0
        noisy[g.random(arr.shape)>=rate]=np.nan
        rec[key]=torch.from_numpy(noisy)
    return rec,(pearson(x,2),clean,power,enc(canonical))
