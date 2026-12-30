from types import SimpleNamespace
import numpy as np

# Net switch, marker loss, phase reversal, call error, primary q, dropout,
# shared bias, second-assay availability, descendant availability, event prior
REGIMES = {
    'linked': (.011,.18,.05,.04,.052,.04,.06,.83,.62,.075),
    'phase': (.010,.14,.28,.035,.04,.035,.07,.91,.65,.085),
    'desert': (.010,.12,.04,.04,.04,.03,.05,.90,.72,.077),
    'hotspots': (.017,.10,.03,.025,.04,.025,.04,.90,.80,.074),
    'slippage': (.010,.18,.05,.04,.045,.04,.49,.82,.70,.081),
    'dropout': (.009,.12,.04,.03,.034,.23,.09,.95,.80,.073),
    'stutter': (.009,.15,.05,.03,.16,.035,.06,.97,.89,.068),
    'single': (.008,.13,.05,.03,.031,.025,.045,.21,.92,.068),
    'collision': (.007,.09,.03,.025,.035,.03,.06,.95,.85,.067),
    'orientation': (.008,.12,.04,.03,.04,.04,.07,.89,.78,.073),
    'depth': (.009,.13,.05,.035,.035,.03,.055,.92,.78,.07),
    'asymmetric': (.012,.15,.05,.03,.045,.04,.07,.85,.66,.08)
}

def sample(name, replicate):
    r = np.random.default_rng([831071, list(REGIMES).index(name), replicate])
    s,miss,f,e,q,d,b,a,h,risk = REGIMES[name]
    s *= 3.0 if name == 'collision' else 4.3
    if name != 'desert':
        e *= 1.65
    q += .04
    risk *= 1.85
    a *= .8 if name == 'phase' else .66
    h *= .52
    n = (5,6,6,6,6,6)[replicate]
    t = 160 - replicate
    if name == 'linked':
        n = (2,3,4,5,6,6)[replicate]
        if replicate == 0:
            t = 2
    p = SimpleNamespace()
    U = r.random
    I = r.integers
    p.pos = np.cumsum(I(1,500000,t))
    p.switch = s*r.uniform(.4,1.6,(t,2))
    if name == 'hotspots':
        p.switch *= np.where(U((t,2))<.14,5,.3)
    if name == 'asymmetric':
        p.switch *= [1.7,.3]
    p.switch[0] = 0
    p.switch[::29,0] = 0
    change = U((t,n,2)) < p.switch[:,None]
    origin = (I(0,2,(n,2))+change.cumsum(0))%2
    p.phase = I(0,2,(t,2))
    p.flip = r.uniform(.4,1.6,(t,2))*f
    p.error = r.uniform(.3,1.7,(t,n,2))*e
    alt = (origin ^ p.phase[:,None] ^ (U((t,2)) < p.flip)[:,None]
           ^ (U((t,n,2)) < p.error))
    alt[U(alt.shape)<miss] = -1
    if name == 'desert':
        alt[np.arange(t)%23<9] = -1
    p.alt = alt
    p.unit = I(1,11,t)
    lengths = I(9,32,(t,2,2))
    if name == 'collision':
        lengths = I(13,26,(t,1,1)) + I(-2,3,(t,2,2))
    lengths.sort(axis=-1)
    p.parents = lengths*p.unit[:,None,None]
    p.orient = r.choice([.01,.99,.5,0.,1.],(t,2),p=[.36,.36,.12,.08,.08])
    if name == 'orientation':
        p.orient[:] = .5
    ordered = U((t,2)) < p.orient
    true = np.take_along_axis(lengths.transpose(0,2,1), origin ^ ordered[:,None], axis=1)
    p.risk = risk*r.uniform(.45,1.55,t)
    p.father = r.uniform(.38,.82,t)
    if name == 'asymmetric':
        p.father = np.where(np.arange(t)%32<16,.98,.02)
    side = (U((t,n))>=p.father[:,None]).astype(int)
    step = r.choice(6,(t,n),p=[.06,.14,.30,.30,.14,.06])
    event = U((t,n))<p.risk[:,None]
    label = event*(1+step+6*side)
    true += (event*np.array([-4,-2,-1,1,2,4])[step])[:,:,None]*(side[:,:,None]==np.arange(2))
    p.depth = I(10,55,(t,n+2))
    p.depth[U(p.depth.shape)<(.085 if name=='depth' else .018)] = 9
    p.valid = (p.depth[:,:2].min(1)>=10)[:,None] & (p.depth[:,2:]>=10)
    p.decay = r.uniform(.55,1.45,(t,n,2))*[q,.024]
    p.dropout = r.uniform(.45,1.55,(t,n,2))*[d,.018]
    p.slip = b*r.uniform(.6,1.4,t)
    bias = (U(t)<p.slip)*(2*I(0,2,t)-1)
    def observe(x,q):
        weights = q[...,None]**np.array([2,1,0,1,2])
        cdf = weights.cumsum(-1)
        noise = (U(x.shape)[...,None]*cdf[...,-1:] > cdf).sum(-1)-2
        return np.where(U(x.shape)<.01,I(1,65,x.shape),x+noise)
    drop = U((t,n,2)) < p.dropout
    source = np.where(drop[:,:,:,None],I(0,2,(t,n,2,1)),np.arange(2))
    z = np.take_along_axis(true[:,:,None],source,axis=-1)
    z[:,:,0] += bias[:,None,None]
    calls = np.sort(observe(z,p.decay[...,None]),axis=-1)
    calls[:,:,1][U((t,n))>=a] = 0
    p.calls = calls*p.unit[:,None,None,None]
    p.link = r.choice([.04,.5,.96],(t,n))
    inherited = np.where(U((t,n))<p.link,true[:,:,0],true[:,:,1])
    p.desc = observe(inherited,np.array(.04))*p.unit[:,None]*(U((t,n))<h)
    return p,(origin,change,label)
