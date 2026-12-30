"""Independent multi-echo acquisition and clean repeats."""
import numpy as np

T,V = 200,160
# Readout scale, dropout duration, fraction missing at random, motion,
# transient probability, profile width, shared variance.
settings = [
 (.130,16,.06,.18,.015,1.10,.956),
 (.105,22,.05,.21,.017,1.25,.958),
 (.145,24,.08,.19,.020,1.15,.94),
 (.115,19,.07,.19,.012,1.05,.94),
 (.130,17,.05,.18,.025,1.10,.95),
 (.110,14,.04,.20,.015,1.05,.95),
 (.118,17,.06,.21,.022,1.18,.952),
 (.107,29,.07,.22,.018,1.13,.95),
 (.102,16,.06,.19,.014,1.06,.95),
 (.104,15,.04,.22,.020,1.15,.948),
 (.138,18,.07,.19,.021,1.08,.93),
 (.151,20,.09,.21,.026,1.16,.94)]
def generate(i):
    r = np.random.default_rng([382197,i])
    normal = r.standard_normal
    noise,gap,missing,motion,spikes,width,shared = settings[i//2]
    network = r.permutation(np.arange(V)%6)
    block = np.arange(60)//5
    t = np.arange(T)[:,None]
    lag = t - ((np.arange(60)+.5)*T/60 + r.uniform(-.58,.58,60))
    basis = np.exp(-.5*(lag/width)**2)-.19*np.exp(-.5*((lag-5)/2.25)**2)
    basis *= 1.32
    library = []
    for k in range(14):
        factors = np.c_[.65*normal((6,6))[network],normal((V,10))]
        factors /= np.linalg.norm(factors,axis=1,keepdims=True)
        library.append(shared*(factors@factors.T)+(1-shared)*np.eye(V))
    library = np.array(library)
    choice = r.integers(14,size=12)
    choice[8] = choice[1]
    amps = np.empty((25,60,V))
    for b,k in enumerate(choice):
        amps[:,block==b] = normal((25,5,V))@np.linalg.cholesky(library[k]).T
    clean = basis@amps
    shift = r.uniform(0,.98,V)
    delayed = clean[0]*(1-shift)+clean[0,np.minimum(t[:,0]+1,T-1)]*shift
    index = np.empty((T,V,3),dtype=np.int64)
    index[:,:,0] = np.arange(V)
    for j in (1,2):
        index[:,:,j] = r.integers(V,size=(20,V)).repeat(10,axis=0)
    drift = np.sin(t/(3+i%5))
    frac = motion*(1+.32*drift)*r.uniform(.65,1.35,(T,V))
    mix = np.stack((1-frac,.62*frac,.38*frac),axis=2)
    nuisance = np.c_[np.ones(T),t/T-.5,drift,np.cos(.8*t),np.sin(1.42*t),
                     np.cumsum(normal((T,2)),axis=0)/14,normal((T,2))*.45]*.16
    sigma = noise*r.uniform(.68,1.32,(T,V))
    y = delayed[t[:,:,None],index]
    y = (y*mix).sum(2)+nuisance@normal((9,V))+sigma*normal((T,V))
    y += (r.random(y.shape)<spikes)*r.choice([-1.,1.],y.shape)*r.uniform(.9,4,y.shape)
    valid = r.random(y.shape)>missing
    valid[r.choice(T,3,replace=False)] = False
    for n in range(6):
        start = r.integers(T-gap+1)
        valid[start:start+gap,network==n] = False
    scan = dict(network=network,block=block,basis=basis,library=library,
                shift=shift,index=index,mix=mix,nuisance=nuisance,sigma=sigma,valid=valid)
    gain = r.uniform(.8,1.2,6)
    polarity = (-1.)**np.arange(T)
    nav = normal(y.shape)*.15
    te = np.array([.45,1.,1.61])+r.uniform(-.055,.055,(T,3))
    echoes = normal((T,V,1))+te[:,None,:]*(y*gain[network]+polarity[:,None]*nav)[...,None]
    return (echoes,nav,polarity,te,gain),scan,clean,y
