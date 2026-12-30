import numpy as np
# endpoint overlap, depth, capture skew, switching, motion persistence,
# ambient level, dropout interval, branch sharing, oscillation
REGIMES = [
 (.07,.88,.60,.10,.89,.36,0,.18,.2),
 (.15,.85,.71,.22,.93,.74,1,.35,.4),
 (.19,1.6,.50,.31,.96,.52,0,.75,.5),
 (.12,1.9,.68,.06,.94,1.4,2,.25,.7),
 (.05,.68,.80,.15,.84,.36,0,.52,.3),
 (.14,1.1,.48,.09,.95,.81,1,.90,.8),
 (.08,1.9,.67,.27,.87,.94,2,.46,.5),
 (.18,.78,.57,.32,.97,.45,0,.66,.9),
 (.10,1.2,.75,.20,.90,.65,1,.30,.6),
 (.16,2.3,.56,.08,.93,.38,0,.80,.4),
 (.06,.74,.64,.14,.96,1.2,2,.15,.7),
 (.11,1.5,.72,.26,.89,.55,1,.55,.5),
]


def draw(r, p):
    return (r.random(p.shape[:-1])[...,None] > p.cumsum(-1)).sum(-1)


def make(seed, regime, n=288):
    r = np.random.default_rng([seed,regime])
    overlap, depth, skew, flip, stick, floor, gap, share, wave = REGIMES[regime]
    T = 9
    k = 2
    depth = (90 if skew < .6 else 100)*depth
    skew = .44 + (skew-.48)*.45
    branch = np.where(r.random((n,3)) < share, r.integers(3,size=(n,1)),
                      r.integers(3,size=(n,3)))
    def anchor(s):
        modules = np.concatenate((1-s, s, 4*s*(1-s), s*np.eye(3)[branch]), axis=2)
        lograte = (np.random.default_rng(4907).uniform(-.4,1.2,24)
                   + 2.1*modules.repeat(4,2) + r.normal(0,.21,modules.shape).repeat(4,2))
        reads = r.poisson(r.gamma(10,np.exp(lograte)/10)*r.lognormal(0,.32,s.shape))
        return np.log1p(reads*240/(reads.sum(-1,keepdims=True)+1)).astype('f')
    start = anchor(r.uniform(0,overlap,(n,3,1)))
    finish = anchor(r.uniform(1-overlap,1,(n,3,1)))
    donor = r
    r = np.random.default_rng([2749,regime])
    panel = np.stack([r.choice(24,k,replace=False) for i in range(T)])
    panel[:4] = panel[0]
    panel[4:] = panel[4]
    gain = depth*r.lognormal(0,.31,(T,k))
    gain[3:3+gap] *= .08
    background = floor*r.uniform(.5,1.8,(T,k))
    mix, switch, step = [], [], []
    for t in range(T):
        a = skew + .002*np.cos(t*1.5)
        mix.append([np.roll([a,.62*(1-a),.38*(1-a)],i) for i in range(3)])
        f = flip*(1+wave*np.sin(1.1*t))
        switch.append((1-f)*np.eye(3)+f*(np.ones((3,3))-np.eye(3))/2)
        mats = np.zeros((3,22,22))
        for j in range(3):
            pulse = wave*np.sin(1.7*t+j)
            for x in range(22):
                for v in (0,1):
                    prob = (1-stick)*(1+pulse*(1-2*(x%2)))
                    if v == x%2:
                        prob = 1-prob
                    for inc,w in enumerate((.28-.2*pulse,.72+.2*pulse)):
                        dest = min(10,x//2+inc*v)
                        mats[j,x,2*dest+v] += w*prob
        step.append(mats)
    instrument = r
    r = donor
    prior = np.zeros((n,3,22))
    prior[:,:,1] = r.uniform(.2,.8,(n,3))
    prior[:,:,0] = 1-prior[:,:,1]
    prior = np.tile(prior[:,:,:2],(1,1,11))
    prior[:,:,16:] = 0
    prior /= 8
    initial = instrument.dirichlet(np.full(3,3.))
    return dict(start=start,finish=finish,prior=prior,initial=initial,step=np.array(step),
                switch=np.array(switch),panel=panel,mix=np.array(mix),
                gain=gain,background=background), r


def sample(b,r,profiles):
    n = len(profiles)
    state = draw(r,b['prior'])
    mode = r.choice(3,n,p=b['initial'])
    truth, modes, reads = [], [], []
    for t, genes in enumerate(b['panel']):
        state = draw(r,b['step'][t,np.arange(3),state])
        mode = draw(r,b['switch'][t,mode])
        x = profiles[np.arange(n)[:,None],np.arange(3),state//2]
        pooled = (np.expm1(x[:,:,genes])*b['mix'][t,mode,:,None]).sum(1)
        reads.append(r.poisson(pooled*b['gain'][t]+b['background'][t]))
        truth.append(state)
        modes.append(mode)
    b['y'] = np.stack(reads,1)
    return np.stack(truth,1), np.stack(modes,1)


def losses(profiles, cell, cap, truth):
    state,mode = truth
    phase = cell.sum(-1)
    target = profiles[np.arange(len(state))[:,None,None],np.arange(3),state//2]
    out = np.einsum('btcp,bcpg->btcg',phase,profiles)
    motion = cell[...,1].sum(-1)
    prob = np.take_along_axis(cell.reshape(*state.shape,22),state[...,None],axis=-1)
    return np.array([np.mean(np.abs(out-target)),np.mean(((phase.cumsum(-1)[...,:10]-(state[...,None]//2<=np.arange(10)))**2).sum(-1)),
                     np.mean((motion-state%2)**2),
                     np.mean(((cap-np.eye(3)[mode])**2).sum(-1)),
                     -np.log(np.maximum(prob,1e-9)).mean()])
