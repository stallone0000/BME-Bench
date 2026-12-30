import math
import torch as t
from acquisition import scanner

# name, P,L,W, slow, period, coherence, gap chance, leakage, background,
# motion scale, noise, fine retention, loss pattern, shared amplitude
runs = [
 ('reference',20,5,4,.32,9,17,0.05,.16,.19,2.6,.021,.23,'',0),
 ('long-gap',21,6,4,.36,10,21,0.11,.20,.17,3.2,.022,.22,'',.21),
 ('rapid',22,5,4,.24,7,16,0.06,.18,.15,2.9,.021,.23,'rows',.18),
 ('slow',23,6,5,.46,11,23,0.07,.19,.21,3.1,.023,.22,'',.26),
 ('heavy-leak',24,5,5,.33,9,18,0.04,.34,.16,2.8,.0204,.24,'',0),
 ('sparse',20,6,4,.34,9,19,0.08,.12,.14,3.4,.021,.15,'',.2),
 ('dropout',21,5,5,.29,8,18,0.05,.16,.18,2.5,.022,.23,'dip',.27),
 ('noise',22,6,5,.36,10,22,0.06,.14,.12,2.7,.0272,.24,'',0),
 ('background',23,5,4,.39,9,17,0.08,.18,.31,3.5,.021,.23,'',.24),
 ('weak-motion',24,6,4,.31,8,15,0.07,.15,.14,2.4,.0204,.24,'',.22),
 ('short-coherence',20,5,6,.27,8,11,0.06,.14,.16,3.0,.021,.24,'',.16),
 ('wide-row-loss',21,6,6,.41,10,22,0.09,.21,.18,3.3,.021,.23,'rows',.25),
]

def generate(index, encoder):
    name,p,l,w,a,period,tau,gaps,leak,bg,ms,sigma,rate,loss,share = runs[index]
    rng = t.Generator().manual_seed(7924187+index*307)
    def rand(*size):
        return t.rand(size, generator=rng, dtype=t.double)
    def normal(*size):
        return t.randn(size, generator=rng, dtype=t.double)
    n,k = p*l,p-w+1
    u = rand(n)
    time = (1.+(u<gaps).double()+(u<gaps/4).double()).cumsum(0)
    lag = time[:,None]-time
    def env(scale):
        return (-.5*(lag/scale)**2).exp()
    eye = t.eye(16,dtype=t.double)
    kernel = (a*env(5)+(1-a)*env(tau)*(2*math.pi/period*lag).cos()
              +.008*env(1.4)+.0008*t.eye(n,dtype=t.double))
    sources = t.linalg.cholesky(kernel) @ normal(n,21)
    systems = sources[:,16:20].clone()
    z = t.linspace(-1,1,n,dtype=t.double)
    systems[:,0] += share*sources[:,20]
    systems[:,2] += share*(4*z).tanh()*sources[:,20]
    load = .53+.33*rand(16)
    x = ((1-load.square()).sqrt()*sources[:,:16]+load*systems.repeat_interleave(4,1))*(.6+.8*rand(16))
    packets = x.reshape(p,l,16)
    def truth(d):
        return t.stack([t.corrcoef(x[i*l:(i+d)*l].T) for i in range(p-d+1)])
    short,archive = truth(2),truth(w)
    phase = t.linspace(0,2*math.pi,k,dtype=t.double)
    frac = (leak*(.8+.2*(phase+index).sin()))[:,None,None]
    mix = eye*(1-frac)+eye[t.randperm(16,generator=rng)]*frac
    v = normal(2,16)
    outer = v[:,:,None]*v[:,None,:]
    background = (.05*eye+bg*outer.mean(0)).repeat(k,1,1)
    profile = normal(16)
    profile /= profile.square().mean().sqrt()
    motion = (ms*profile[:,None]*profile).repeat(k,1,1)
    # Residual motion intervals after censoring
    center = 1+rand(1)*(k-3)
    distance = (t.arange(k)-center).abs()
    power = .012+.036*rand(k)+(.53+.37*rand(1))*(-.5*(distance/(1.+.3*(index%4)))**2).exp()
    c = scanner(archive,mix,background+power[:,None,None]*motion)
    s = (2*(rand(k,8)<.5).double()-1).repeat_interleave(2,1)
    observed = []
    for arr,prob in zip(encoder(c*s[:,:,None]*s[:,None,:]),(rate,.52)):
        keep = rand(*arr.shape)
        if loss=='rows':
            keep[:,3::7] = 1
        if loss=='dip':
            keep[k//2:k//2+2] *= 1.8
        observed.append((arr+sigma*normal(*arr.shape)).masked_fill(keep>=prob,t.nan))
    return dict(length=l,width=w,mean=packets.mean(1),sd=packets.std(1,correction=0),
                pilot=packets[:,0]+.24*normal(p,16),pilot_sd=.24,kernel=kernel,
                mixing=mix,nuisance=background,motion=motion,sigma=sigma,
                fine=observed[0],coarse=observed[1]), (short,archive,power,encoder(c))
