"""Private multi-echo, partial-volume fMRI phantoms."""
import numpy as np

# Name, readout noise, PSF spill, independent censoring, block loss,
# transient rate, nuisance scale, phase spread, independent variance, global gaps.
REGIMES = [
    ('rapid-motion', .103,.52,.08,.19,.046,.58,.62,.13,1),
    ('long-voids', .084,.34,.06,.35,.018,.36,.46,.14,2),
    ('thermal', .166,.30,.08,.20,.013,.39,.42,.18,1),
    ('drifting-field', .082,.32,.09,.19,.024,.84,.47,.19,1),
    ('through-plane', .094,.58,.05,.16,.018,.44,.76,.18,1),
    ('respiratory', .092,.37,.06,.22,.024,.69,.61,.12,2),
    ('burst-loss', .100,.40,.13,.21,.022,.45,.55,.14,4),
    ('weak-coupling', .078,.34,.04,.20,.017,.34,.56,.26,1),
    ('spikes', .083,.35,.07,.17,.072,.52,.46,.15,1),
    ('focal-shadow', .087,.45,.04,.26,.019,.46,.62,.11,1),
    ('spin-history', .115,.41,.10,.18,.034,.73,.51,.17,2),
    ('joint-stress', .132,.50,.12,.26,.038,.54,.69,.17,3)
]


def phantom(regime, subject, calibrate):
    rng = np.random.default_rng(812779 + regime*137 + 19*subject)
    name, noise, spill, loss, void, spikes, drift, delay, diag, gaps = REGIMES[regime]
    T, V = 200, 160
    net = rng.permutation(np.repeat(np.arange(6), [18,32,34,22,21,33]))
    time = np.arange(T)
    # A signed atlas covariance library. Only part of the modular structure
    # persists across recruitment states. Shared anatomy varies with subject.
    def normalize(a):
        return a/np.linalg.norm(a,axis=1,keepdims=True)
    common = np.eye(6)[net]
    bridge = normalize(rng.normal(size=(V,5)))
    diag *= .36
    library = []
    for k in range(14):
        sub = normalize(.56*rng.normal(size=(V,9)) + rng.normal(size=(6,9))[net]*.48)
        w = np.column_stack([.33*common,.21*bridge,.93*sub])
        g = normalize(w)
        library.append((1-diag)*(g@g.T)+diag*np.eye(V))
    library = np.array(library)
    block = np.repeat(np.arange(30),2)
    state = rng.integers(len(library),size=len(np.unique(block)))
    if subject:
        state[3] = state[1]
    centers = (np.arange(60)+.5)*(T/60)-.5 + rng.uniform(-.52,.52,60)
    dt = time[:,None]-centers
    width = rng.uniform(1.45,2.55,(1,60))
    basis = np.exp(-.5*(dt/width)**2) - .23*np.exp(-.5*((dt-5.8)/3.4)**2)
    basis /= np.linalg.norm(basis,axis=1,keepdims=True)
    z = np.vstack([rng.normal(size=(2,V))@np.linalg.cholesky(library[k]).T for k in state])
    clean = basis@z

    shift = rng.uniform(0,delay,V)
    timed = clean + shift*(clean[np.minimum(time+1,T-1)]-clean)
    # Piecewise changing neighbours under motion, with focal susceptibility loss.
    groups = rng.permutation(V).reshape(-1,8)
    a,b = [np.roll(groups,j,axis=1).ravel()[np.argsort(groups.ravel())] for j in (1,-1)]
    index = np.broadcast_to(np.stack([np.arange(V),a,b],1),(T,V,3)).copy()
    movement = np.repeat(rng.uniform(0,1,50),4)
    index[movement>.72,:,2] = np.roll(a,7)
    frac = spill*(.33+.54*movement[:,None]+.20*rng.random((T,V)))
    mix = np.stack([1-frac,.62*frac,.38*frac],2)
    signal = (mix*timed[time[:,None,None],index]).sum(-1)
    phase = np.cumsum(.48*np.pi+.09*rng.standard_normal(T))
    if name == 'respiratory':
        phase *= .43
    event = (rng.random(T)<.08)*rng.normal(size=T)
    history = np.convolve(event,np.exp(-np.arange(14)/3.2))[:T]
    nuisance = np.stack([np.ones(T), np.linspace(-1,1,T),np.cos(time*.054),
                         np.sin(phase),np.cos(phase),movement,event,history,
                         np.sin(time*rng.uniform(.19,.32)+.7)],1)
    nuisance /= np.sqrt(np.mean(nuisance**2,axis=0))
    nuisance *= drift/np.sqrt(nuisance.shape[1])
    signal += nuisance@rng.normal(size=(nuisance.shape[1],V))
    sigma = noise*(rng.uniform(.69,1.23,V)+.28*movement[:,None])
    signal += sigma*rng.normal(size=signal.shape)
    signal += (rng.random(signal.shape)<spikes)*rng.normal(0,1.72,signal.shape)
    valid = rng.random(signal.shape)>loss
    for k in range(5):
        ids = rng.choice(V,round(V*void),replace=False)
        if name == 'focal-shadow':
            ids = np.unique(np.r_[ids[:22],np.flatnonzero(net==k)])
        valid[k*40:(k+1)*40,ids] = False
    for t in rng.choice(T-5,gaps,replace=False):
        valid[t:t+4] = False
    # Log echoes in percent at TE / 30 ms. Common mode and a polarity-dependent
    # navigator contribution do not belong to the target response.
    gain = rng.uniform(.65,1.35,6)
    te = np.array([.4,1.,1.6])+rng.uniform(-.09,.09,(T,3))
    polarity = rng.choice([-1.,1.],T)
    navigator = np.sin(phase)[:,None]*rng.normal(0,.59,V)
    echo = (signal*gain[net]+polarity[:,None]*navigator)[:,:,None]*te[:,None,:]
    echo += rng.normal(size=(T,V,1))
    raw = (echo,navigator,polarity,te,gain)
    y = calibrate(raw,net)
    if not np.allclose(y,signal,atol=1e-10,rtol=0):
        raise ValueError('instrument calibration mismatch')
    y[~valid] = 0.
    data = dict(network=net, basis=basis, block=block, library=library,
                nuisance=nuisance, sigma=sigma, valid=valid, shift=shift,
                index=index, mix=mix)
    # Independent cohort sharing the recruitment schedule, with each trace
    # centered within its own window before pooling covariance.
    chol = np.linalg.cholesky(library)
    coef = np.concatenate([rng.normal(size=(24,2,V)) @ chol[k].T for k in state],axis=1)
    cohort = basis @ coef
    reference = []
    for window in [cohort,*np.split(cohort,5,axis=1)]:
        samples = window-window.mean(1,keepdims=True)
        reference.append(np.corrcoef(samples.reshape(-1,V).T))
    return y, data, clean, np.array(reference)
