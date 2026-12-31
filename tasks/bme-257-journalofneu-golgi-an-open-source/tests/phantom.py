import numpy as np

# gap (mm), bending (mm), pose concentration, log coupling SD, log sweep SD,
# independent SD, contamination, measured fraction, center diameter (um), axial stretch
FAMILIES = [
    (.36,.10,1.4,.20,.11,.036,.05,.53,8,1.45),
    (.21,.14,.40,.23,.13,.045,.06,.48,7,1.25),
    (.55,.08,.70,.32,.16,.032,.04,.45,9,1.75),
    (.33,.19,.30,.29,.12,.050,.08,.56,6,1.30),
    (.26,.16,2.1,.22,.18,.034,.05,.40,8,1.65),
    (.39,.08,.80,.38,.12,.042,.09,.52,7,1.40),
    (.42,.14,1.7,.22,.15,.041,.05,.38,5,1.55),
    (.30,.17,.52,.26,.19,.035,.08,.53,9,1.50),
    (.24,.10,1.1,.28,.14,.050,.05,.42,6,1.80),
    (.54,.18,.45,.28,.16,.043,.06,.51,8,1.35),
    (.28,.12,.75,.24,.13,.037,.10,.43,7,1.25),
    (.32,.15,.36,.34,.19,.042,.08,.46,6,1.55),
]


def patterns(rng, n, mode):
    out = []
    for i in range(n):
        w = np.zeros(20)
        c = rng.integers(20)
        if (i+mode)%5 == 0:
            c = 5+c%10
            w[[c-5,c+5]] = [.5,.5]
            w[c] = -1
        elif (i+mode)%5 == 1:
            w[c] = -1
            w[(c+rng.integers(1,20))%20] = 1
        else:
            k = rng.integers(5, 18 if mode == 0 else 15)
            ids = rng.choice(20, k, replace=False)
            split = rng.integers(2,k-1)
            w[ids[:split]] = -rng.dirichlet(np.full(split,1.8))
            w[ids[split:]] = rng.dirichlet(np.full(k-split,1.8))
        out.append(w)
    return np.array(out)


def phantom(seed, family, steering, selectivity):
    rng = np.random.default_rng(seed)
    gap,bend,conc,gSD,bSD,noise,bad,keep,d0,stretch = FAMILIES[family]
    F, N, E, M, Q = 72,83,3,96,48
    branch = rng.permutation(np.arange(F)%2)
    # Curved tracts through the cuff with separated distal endings.
    theta = rng.uniform(-np.pi,np.pi)
    phi = rng.normal(0, .52 + .12*(family%4), F) + theta + branch*np.pi
    radius = rng.uniform(.27,.78,F)
    z = np.linspace(-8.2,8.2,N)
    xy = np.exp(1j*phi[:,None])*radius[:,None]
    xy = xy + bend*np.exp(1j*(.35*z + rng.uniform(-np.pi,np.pi,(F,1))))
    xy += np.exp(1j*theta)*(1-2*branch[:,None])*np.maximum(z-4,0)**2*.09
    xyz = np.stack([xy.real,xy.imag,np.broadcast_to(z,xy.shape)],axis=-1)
    c = np.arange(20)
    fields = []
    for rot,shift in [(-1,-1),(1,-1),(-1,1),(1,1)]:
        contact = (1+gap+shift*.14)*np.exp(1j*(2*np.pi*c/5 + rot*.33))
        dz = z[:,None] - (c//5-1.5+shift*.23)
        r2 = np.abs(xy[:,:,None]-contact)**2 + (dz/stretch)**2 + .22**2
        fields.append(1000/(4*np.pi*.24*stretch*np.sqrt(r2)))
    d = dict(xyz=xyz.reshape(-1,3), lengths=np.full(F,N), ve=np.concatenate(fields,axis=2).reshape(-1,80),
             branch=branch)
    bank, off = steering.load_af(d['xyz'],d['lengths'],d['ve'])
    mix = rng.dirichlet(np.full(4,conc), E)
    g = np.exp(np.clip(rng.normal(0,gSD*.8,(E,20)), -.76,.76))
    g /= g.mean(axis=1,keepdims=True)
    diam = np.clip(d0*np.exp(rng.normal(0,.32,F)),2.5,15)
    rho = 10*(8/diam)**1.35*np.exp(rng.normal(0,.19,F))
    rho = rho.clip(.5,180)
    tau = 155*(8/diam)**.55*np.exp(rng.normal(0,.22,F))
    tau = tau.clip(15,1200)
    w = np.array([patterns(rng,M,0) for _ in range(E)])
    pw = np.exp(rng.uniform(np.log(48),np.log(620),(E,M)))
    peak = steering.drives(bank,off,mix,g,w)
    reference = selectivity.thresholds(peak,pw,rho,tau)
    # Meter drift shared across recordings in one pulse sweep. Each epoch has
    # a geometric-mean current reference. Some readings lose spike identity.
    bias = rng.normal(0,bSD,(E,M))
    bias -= bias.mean(axis=1,keepdims=True)
    eps = rng.normal(0,noise,reference.shape)
    # Intermittent loss of the first spike or pickup of a neighbor.
    direction = np.where(diam < d0, 1., -1.)[None,:,None]
    confused = rng.random(reference.shape) < (bad + .12)
    eps += confused*direction*rng.uniform(.26,.72,reference.shape)
    obs = reference * np.exp(eps + bias[:,None,:])
    mask = rng.random(obs.shape) < keep
    drop = rng.random((E,F,1)) < .075
    drop &= drop.cumsum(axis=0) <= 1
    mask &= ~drop
    obs[~mask] = np.nan
    d.update(diameter=diam, pattern=w, width=pw, measured=obs)
    probes = np.array([patterns(rng,Q,1) for _ in range(E)])
    widths = np.exp(rng.uniform(np.log(35),np.log(920),(E,Q)))
    return d, (bank, off, mix, g, rho, tau, probes, widths)
