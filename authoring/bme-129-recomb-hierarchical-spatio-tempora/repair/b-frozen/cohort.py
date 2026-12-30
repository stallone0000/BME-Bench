import torch as T
from acquisition import scanner

# Width, packet size, run length, temporal scale, gap rate, erasure, leakage, motion pattern
design = [
 (4,5,20,3.2,.00,.22,.05,0), (5,6,24,3.4,.02,.25,.09,0),
 (6,5,32,3.3,.04,.28,.12,1), (4,6,28,3.5,.06,.32,.08,1),
 (5,5,26,3.2,.03,.36,.10,2), (6,6,22,3.6,.01,.25,.14,2),
 (4,5,31,3.1,.02,.31,.15,3), (5,6,27,3.4,.05,.32,.13,3),
 (6,5,25,3.3,.03,.35,.08,4), (4,6,23,3.5,.04,.27,.11,4),
 (5,5,29,3.2,.06,.30,.12,5), (6,6,30,3.6,.02,.29,.10,5)]

def pearson(x, d):
    z = x.unfold(0,d,1).transpose(1,2).flatten(2)
    z = z-z.mean(-1,keepdim=True)
    z = z/z.norm(dim=-1,keepdim=True)
    return z@z.mT

def make(i, encoder):
    w,l,p,scale,gaps,erase,leak,mode = design[i]
    T.manual_seed(930713+137*i)
    k,n = p-w+1,p*l
    time = (1+(T.rand(n)<gaps).double()).cumsum(0)
    dt = time[:,None]-time
    kernel = .79*T.exp(-.5*(dt/scale)**2)+.21*T.cos(.48*dt)*T.exp(-.5*(dt/7)**2)
    kernel = .99999*kernel+.00001*T.eye(n)
    z = T.linalg.cholesky(kernel)@T.randn(n,24)
    phase = T.linspace(0,6.28,n)
    systems = z[:,16:20]+.62*phase[:,None].add(T.arange(4)).sin()*z[:,20:]
    x = z[:,:16]+.65*systems.repeat_interleave(4,1)
    x += .32*phase.cos()[:,None]*systems.roll(1,1).repeat_interleave(4,1)
    x = (x*(.45+.6*T.rand(16))).reshape(p,l,16)
    u = T.linspace(0,1,k)
    power = [.48+.39*T.sin(9*u),.08+.91*T.exp(-90*(u-.45)**2),
             (u>.5).double(),.05+.9*u,.9*T.rand(k),.5+.47*T.cos(24*u)][mode]
    I = T.eye(16)
    mixing = I+leak*(T.randn(16,16)+u[:,None,None]*T.randn(16,16))/4
    a = T.randn(k,16,5)
    nuisance = .035*I+.012*(a@a.mT)
    b = T.randn(16,2)+.4*T.sin(6*u[:,None,None])*T.randn(16,2)
    motion = .09*I+.11*(b@b.mT)
    short,archive = pearson(x,2),pearson(x,w)
    full = encoder(scanner(archive,mixing,nuisance+power[:,None,None]*motion))
    sigma = .0025+.00035*(i%3)
    ps = .035+.005*(i%4)
    obs = []
    for y in full:
        mask = T.rand_like(y)<erase
        if mode==4:
            mask[k//2,:3] = True
        obs.append((y+sigma*T.randn_like(y)).masked_fill(mask,float('nan')))
    r = dict(length=l,width=w,mean=x.mean(1),sd=x.std(1,unbiased=False),
             pilot=x[:,0]+ps*T.randn(p,16),pilot_sd=ps,kernel=kernel,
             mixing=mixing,nuisance=nuisance,motion=motion,sigma=sigma,
             fine=obs[0],coarse=obs[1])
    return r,(short,archive,full,power)
