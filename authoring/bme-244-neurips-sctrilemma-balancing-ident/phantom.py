import numpy as np
from scipy.special import softmax
from panel import ROOT

# Depth, block bias, ambient, efficiency variation, dropout, skew,
# biological response, dispersion, probe attrition, slope alignment
families = [
 ('capture',    570,.72,.17,.40,.12,1.0,.53,45,.04,.45),
 ('ambient',    730,.45,.36,.36,.13,1.3,.55,42,.04,.46),
 ('thin',       305,.43,.19,.41,.04,1.0,.55,47,.03,.54),
 ('censor',     780,.47,.15,.44,.20,1.2,.53,41,.05,.50),
 ('imbalance',  650,.56,.20,.48,.14,2.1,.54,46,.03,.50),
 ('state',      750,.49,.18,.48,.07,1.2,.93,42,.04,.62),
 ('efficiency', 720,.48,.16,.80,.06,1.1,.55,45,.04,.48),
 ('aliased',    690,.48,.14,.51,.05,1.2,.56,43,.04,.85),
 ('lostProbes', 750,.48,.17,.40,.13,1.1,.56,45,.16,.53),
 ('noisy',      720,.50,.18,.43,.07,1.1,.55,12,.04,.45),
 ('mixed',      500,.54,.23,.50,.14,1.4,.62,41,.06,.45),
 ('switch',     850,.65,.22,.59,.15,1.5,.64,42,.06,.58),
]

def sample(seed, family):
    _,depth,bias,ambient,scale,drop,skew,response,phi,loss,alignment = families[family]
    r=np.random.default_rng(seed)
    g=r.standard_normal
    with np.load(ROOT/'panel.npz') as panel:
        ref,v=panel['reference'].astype(float),panel['programs'].astype(float)
    D,B,M=8,32,36
    n=B*M
    b=np.repeat(r.permutation(np.arange(B)),M)
    d=b//4
    phase=(b%4>=2).astype(int)
    mix=softmax(skew*(g((D,6))[d]+.45*g((B,6))[b]),1)
    l=(r.random((n,1))>mix.cumsum(1)).sum(1)
    # Paired conditions, asynchronous activation within each sample
    direction=np.array([.95,-.35,.2])+g((6,3))*.3
    state=.65*g((n,3))+.34*g((D,3))[d]+response*(2*phase[:,None]-1)*direction[l]
    state=state.clip(-2.3,2.3)
    logcell=np.log(ref[l])+(v[l]*state[:,:,None]).sum(1)+.079*g((n,72))
    clean=softmax(logcell,1)
    # Heterogeneous capture on each sublibrary and partially failed probes
    axis=v[:,0].mean(0)
    axis=alignment*axis/axis.std()+np.sqrt(1-alignment**2)*g(72)
    axis=(axis-axis.mean())/axis.std()
    efficiency=scale*(.78*g(n)+.6*g(B)[b])
    track=efficiency+.32*g(n)
    gain=bias*(.64*g((D,72))[np.arange(B)//4]+.77*g((B,72)))
    gain-=r.uniform(1.9,3.8,(B,72))*(r.random((B,72))<loss)
    standard=ref.mean(0)
    cal=r.poisson(520*softmax(np.log(standard)+gain,1))
    soup=softmax(np.log(ref[r.integers(0,6,B)])+.58*g((B,72)),1)
    empty=r.poisson(6000*soup)
    lib=(depth*np.exp(.37*g(n))).clip(150,2400)
    f=(ambient*(depth/lib)**.63*np.exp(.25*g(n))).clip(.03,.56)
    tracer=np.clip(f+.045*g(n),0,.65)
    pre=(1-f[:,None])*clean+f[:,None]*soup[b]
    mu=lib[:,None]*softmax(np.log(pre)+gain[b]+efficiency[:,None]*axis,1)
    x=r.negative_binomial(phi,phi/(phi+mu))
    x[r.random(x.shape)<drop]=0
    order=r.permutation(n)
    assert x.sum(1).min()>0
    return (dict(counts=x[order],block=b[order],standard=cal,empty=empty,
                 axis=axis,track=track[order],tracer=tracer[order]),
            (clean[order],l[order]))
