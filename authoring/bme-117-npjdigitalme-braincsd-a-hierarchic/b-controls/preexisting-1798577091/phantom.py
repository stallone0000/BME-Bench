"""Simultaneous slice packets, recurrent recruitment and independent repeats."""
import numpy as np

T, V = 200, 160
# noise, gap, censor, spikes, width, shared, packet innovation, history scale,
# pose persistence, recovery, carry, transit span in TR
settings = [
 (.082,17,.05,.012,1.05,.976,.43,.57,.59,.60,.62,1.25),
 (.079,32,.05,.014,1.12,.979,.27,.60,.81,.62,.54,1.40),
 (.113,18,.07,.013,1.08,.972,.28,.62,.77,.53,.58,1.15),
 (.078,21,.06,.014,1.20,.978,.24,.93,.90,.78,.62,1.15),
 (.086,20,.05,.015,1.03,.975,.36,.86,.68,.74,.55,1.30),
 (.077,16,.05,.012,1.06,.972,.27,.51,.74,.65,.74,1.25),
 (.085,17,.12,.012,1.11,.976,.32,.77,.82,.69,.59,1.22),
 (.084,24,.05,.013,1.18,.950,.30,.66,.75,.66,.52,1.18),
 (.078,16,.06,.035,1.05,.974,.34,.67,.76,.64,.59,1.28),
 (.078,19,.05,.013,1.00,.973,.30,.59,.83,.55,.53,1.65),
 (.081,22,.05,.014,1.25,.981,.29,.76,.86,.63,.72,1.30),
 (.101,27,.09,.024,1.15,.969,.39,.81,.72,.73,.65,1.45)]


def generate(i):
    r = np.random.default_rng([2916485,i])
    normal = r.standard_normal
    noise,gap,missing,spikes,width,shared,sd,spin,ar,rho,carry,span = settings[i//2]
    network = r.permutation(np.repeat(np.arange(6),[18,32,34,22,21,33]))
    block = np.arange(60)//5
    t = np.arange(T)[:,None]
    lag = t - ((np.arange(60)+.5)*T/60 + r.uniform(-.58,.58,60))
    basis = np.exp(-.5*(lag/width)**2)-.19*np.exp(-.5*((lag-5)/2.25)**2)
    basis *= 1.32
    library = []
    for k in range(14):
        factors = np.c_[.72*normal((6,6))[network],normal((V,8))]
        factors /= np.linalg.norm(factors,axis=1,keepdims=True)
        library.append(shared*(factors@factors.T)+(1-shared)*np.eye(V))
    library = np.array(library)
    gate = np.array([r.permutation([.06,.10,.17,.83,.90,.94]) for _ in range(12)])
    memory = r.uniform(carry-.26,carry+.12,(60,6))
    memory[0] = 0
    events = np.empty((25,60,V))
    for b in range(12):
        k,j = r.choice(14,size=2,replace=False)
        a = gate[b,network]
        events[:,block==b] = (
            (normal((25,5,V))@np.linalg.cholesky(library[k]).T)*np.sqrt(a)
            + (normal((25,5,V))@np.linalg.cholesky(library[j]).T)*np.sqrt(1-a))
    for l in range(1,60):
        h = memory[l,network]
        events[:,l] = events[:,l-1]*h + events[:,l]*np.sqrt(1-h*h)
    clean = basis@events
    # Parcel transit on the common grid precedes slice sampling.
    transit = r.uniform(0,span,V)
    left = np.maximum(0,t-transit)
    lo = np.floor(left).astype(int)
    v = np.arange(V)
    vascular = (1-left+lo)*clean[0,lo,v]+(left-lo)*clean[0,np.minimum(lo+1,T-1),v]
    shift = r.uniform(0,.98,V)
    delayed = vascular*(1-shift)+vascular[np.minimum(t[:,0]+1,T-1)]*shift
    index = np.empty((T,V,3),dtype=np.int64)
    index[:,:,0] = np.arange(V)
    for j in (1,2):
        index[:,:,j] = r.integers(V,size=(20,V)).repeat(10,axis=0)
    drift = np.sin(t/(3+i%5))
    frac = r.uniform(.20,.31,(T,V))*(1+.12*drift)
    mix = np.stack((1-frac-.09,frac,np.full_like(frac,.09)),axis=2)
    slope = .94*frac*r.choice([-1.,1.],V)
    packet = r.permutation(np.arange(V)%5)
    sensitivity = spin*r.uniform(.55,1.45,V)*r.choice([-1.,1.],V)
    decay = r.uniform(rho-.06,rho+.06,5)
    motion = np.zeros(5)
    state = np.zeros(5)
    y = np.empty((T,V))
    for u in range(T):
        old = motion
        motion = np.clip(ar*old+sd*normal(5),-1,1)
        state = decay*state+motion-old
        transfer = slope[u]*motion[packet]
        weights = mix[u].copy()
        weights[:,0] -= transfer
        weights[:,1] += transfer
        y[u] = (delayed[u,index[u]]*weights).sum(1)+state[packet]*sensitivity
    nuisance = np.c_[np.ones(T),t/T-.5,drift,np.cos(.8*t),np.sin(1.42*t),
                     np.cumsum(normal((T,2)),axis=0)/14,normal((T,2))*.45]*.16
    sigma = noise*r.uniform(.68,1.32,(T,V))
    y += nuisance@normal((9,V))+sigma*normal((T,V))
    y += (r.random(y.shape)<spikes)*r.choice([-1.,1.],y.shape)*r.uniform(.9,4,y.shape)
    valid = r.random(y.shape)>missing
    valid[r.choice(T,3,replace=False)] = False
    for n in range(6):
        start = r.integers(T-gap+1)
        valid[start:start+gap,network==n] = False
    scan = dict(network=network,block=block,basis=basis,library=library,
                shift=shift,index=index,mix=mix,nuisance=nuisance,sigma=sigma,valid=valid,
                gate=gate,memory=memory,span=np.array(span),slope=slope,packet=packet,
                decay=decay,sensitivity=sensitivity,ar=np.array(ar),sd=np.array(sd))
    gain = r.uniform(.8,1.2,6)
    polarity = (-1.)**np.arange(T)
    nav = normal(y.shape)*.15
    te = np.array([.45,1.,1.61])+r.uniform(-.055,.055,(T,3))
    echoes = normal((T,V,1))+te[:,None,:]*(y*gain[network]+polarity[:,None]*nav)[...,None]
    return (echoes,nav,polarity,te,gain),scan,clean,y
