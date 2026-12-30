"""Independent simulator of autosomal transmission and consensus length assays."""
from types import SimpleNamespace
import numpy as np

# SNV missing, phase risk, SNV error, phase anchor frequency, stutter,
# dropout, replicate availability, shared length slippage, map scale, near alleles
PANELS = [
 (.40,.12,.09,.68,.070,.08,.72,.10,1.0,.35),
 (.72,.06,.07,.83,.065,.05,.59,.07,1.0,.47),
 (.26,.29,.08,.72,.075,.07,.68,.10,1.2,.32),
 (.48,.16,.12,.32,.055,.06,.80,.08,1.1,.40),
 (.48,.12,.09,.72,.185,.07,.64,.18,1.0,.45),
 (.51,.14,.08,.77,.060,.27,.57,.09,1.0,.30),
 (.42,.15,.09,.58,.072,.12,.21,.09,1.2,.42),
 (.34,.17,.12,.74,.081,.11,.46,.35,1.1,.45),
 (.57,.18,.10,.76,.085,.07,.61,.10,1.7,.40),
 (.39,.20,.09,.75,.060,.08,.64,.12,1.1,.88),
 (.55,.22,.12,.54,.115,.13,.53,.17,1.4,.45),
 (.66,.19,.14,.63,.105,.16,.43,.21,1.5,.69)
]
COUNT = 6

def chromosome(regime, chrom):
    g = np.random.default_rng([190236, regime, chrom])
    miss, ph, err, anchor, st, dr, avail, sl, scale, near = PANELS[regime]
    t, n = 144, 5 + chrom%2
    rand = lambda *s: g.random(s)
    # Piecewise coverage and linkage. Physical gaps include marker deserts.
    z = np.repeat(g.uniform(.5,1.55,12),12)
    gap = np.maximum(20000, (g.gamma(1.25,850000,t)).astype(int))
    pos = np.cumsum(gap)
    dist = gap[:,None]*scale*g.lognormal(-.32,.8,(t,2))*[1.e-8,1.34e-8]
    switch = np.minimum(.23, .5*(1-np.exp(-2*dist)))
    switch[0] = 0
    cross = rand(t,n,2)<switch[:,None,:]
    first = (np.cumsum(cross,0)+g.integers(2,size=(1,n,2)))%2
    phase = g.integers(2,size=(t,2))
    flip = np.minimum(.48,ph*z[:,None]*g.uniform(.1,1.9,(t,2)))
    error = np.minimum(.43,err*z[:,None,None]*g.uniform(.3,1.7,(t,n,2)))
    wrong = rand(t,2)<flip
    alt = first ^ phase[:,None,:] ^ wrong[:,None,:] ^ (rand(t,n,2)<error)
    alt[rand(t,n,2)<miss*z[:,None,None]] = -1

    unit = g.choice([1,2,3,4,5,6,8,10],t)
    base = g.integers(14,27,(t,1,1))
    copies = base + g.integers(-5,6,(t,2,2))
    close = rand(t,2,2)<near
    copies = np.where(close,base+g.integers(-1,2,(t,2,2)),copies)
    copies.sort(axis=2)
    parents = copies*unit[:,None,None]
    orient = np.where(rand(t,2)<anchor, g.choice([.02,.1,.90,.98],(t,2)),.5)
    lower_first = rand(t,2)<orient
    index = first ^ lower_first[:,None,:]
    inherited = copies[np.arange(t)[:,None,None],np.arange(2),index]
    # Candidate enrichment is known per locus, before any observations.
    risk = g.uniform(.045,.175,t)
    father = g.uniform(.56,.82,t)
    event = rand(t,n)<risk[:,None]
    side = (rand(t,n)>=father[:,None]).astype(int)
    step = g.choice(6,(t,n),p=[.06,.14,.30,.30,.14,.06])
    label = np.where(event,1+6*side+step,0)
    child = inherited.copy()
    child[np.arange(t)[:,None],np.arange(n),side] += event*np.array([-4,-2,-1,1,2,4])[step]

    depth = g.poisson(25/np.maximum(.5,z[:,None]),(t,n+2))
    valid = (depth[:,:2].min(1)[:,None]>=10)&(depth[:,2:]>=10)
    decay = np.minimum(.38,st*z[:,None,None]*g.uniform(.55,1.45,(t,n,2))*[1.,.52])
    dropout = np.minimum(.49,dr*z[:,None,None]*g.uniform(.5,1.5,(t,n,2))*[1.,.72])
    slip = np.minimum(.48,sl*z)
    bias = g.choice([-1,1],t)*(rand(t)<slip)
    order = np.broadcast_to(child[:,:,None,:],(t,n,2,2)).copy()
    lost = rand(t,n,2)<dropout
    keeper = g.integers(2,size=(t,n,2,1))
    order = np.where(lost[:,:,:,None],np.take_along_axis(order,keeper,3),order)
    order[:,:,0,:] += bias[:,None,None]
    def noisy(x,q):
        # Discrete truncated errors and a diffuse outlier component
        q = np.broadcast_to(q,x.shape)
        weights = q[...,None]**np.array([2,1,0,1,2])
        cdf = np.cumsum(weights,-1)
        err = (rand(*x.shape,1)*cdf[...,-1:] > cdf[...,:-1]).sum(-1)-2
        return np.where(rand(*x.shape)<.01,g.integers(1,65,x.shape),x+err)
    calls = np.sort(noisy(order,decay[:,:,:,None]),axis=-1)*unit[:,None,None,None]
    calls[:,:,1,:] *= (rand(t,n)<avail/np.maximum(z[:,None],.6))[:,:,None]
    link = g.choice([.03,.15,.5,.85,.97],(t,n))
    transferred = np.where(rand(t,n)<link,child[:,:,0],child[:,:,1])
    desc = noisy(transferred,.04)*unit[:,None]
    desc[:,2:] = 0
    desc[rand(t,n)<.24*z[:,None]] = 0
    raw = SimpleNamespace(pos=pos,switch=switch,phase=phase,flip=flip,error=error,
        alt=alt,unit=unit,parents=parents,orient=orient,risk=risk,father=father,
        depth=depth,valid=valid,decay=decay,dropout=dropout,slip=slip,calls=calls,
        link=link,desc=desc)
    return raw, (first,cross,label)
