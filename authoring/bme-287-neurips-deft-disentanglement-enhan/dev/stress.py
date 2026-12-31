"""Independent physical sweep for adapter repair. Only scoring is shared."""
from types import SimpleNamespace
import numpy as np

# name, cortical width, noise, dropout, static SD, drift, ocular, muscle, depth, duration
REGIMES = [
    ('dispersion', .64, 2.1, .09, .42, .15, 13, 14, .85, 5),
    ('amplifier', .60, 2.50, .08, .29, .14, 13, 12, .85, 5),
    ('overlap', .72, 2.1, .08, .30, .14, 13, 16, .86, 5),
    ('temporalis', .62, 2.0, .09, .27, .16, 10, 29, .87, 4),
    ('contact', .60, 2.0, .17, .30, .13, 14, 14, .86, 5),
    ('settling', .62, 2.1, .09, .29, .25, 12, 14, .81, 4),
    ('faint_contact', .65, 2.40, .13, .32, .14, 14, 16, .69, 5),
    ('deep_broad', .68, 2.2, .09, .29, .15, 13, 16, 1.02, 5),
    ('faint_noise', .61, 2.45, .09, .31, .13, 13, 13, .71, 4),
    ('bursts', .67, 2.1, .10, .32, .17, 24, 22, .95, 4),
    ('deep_noise', .67, 2.38, .10, .30, .14, 14, 15, 1.03, 5),
    ('motion', .64, 2.2, .13, .35, .19, 16, 18, .95, 4),
]

def specs(seed):
    return [SimpleNamespace(cohort_id=i, name=r[0], family=r[0], seed=seed)
            for i,r in enumerate(REGIMES)]

def generate_cohort(spec, k_cal=48, b_query=288):
    i = spec.cohort_id
    _, width, sd, loss, spread, drift, eye, muscle, depth, duration = REGIMES[i]
    rng = np.random.default_rng([spec.seed,i])
    n = k_cal + b_query
    # Offset the temporal field left or right, with a contralateral shoulder.
    x,y = np.meshgrid(np.linspace(-1,1,4),np.linspace(1,-1,4))
    centers = np.tile([[-.62,-.15],[0,-.55],[.62,-.15],[0,1.1],[.90,.00]], (n,1,1))
    centers[:,4,0] *= rng.choice([-1,1],n)
    centers += rng.normal(0,.055,centers.shape)
    wx = np.array([width]*3+[.86,.56])
    wy = np.array([width]*3+[.51,.68])
    def field(sign):
        return np.exp(-.5*(((x.reshape(1,16,1)-sign*centers[:,None,:,0])/wx)**2
                           +((y.reshape(1,16,1)-centers[:,None,:,1])/wy)**2))
    maps = field(1) + field(-1)*[0,0,0,0,-.12]
    maps /= maps.max(1,keepdims=True)
    w = np.arange(16)[None,:,None]
    s = np.clip(rng.normal(-.02,.20,(n,1)) + rng.normal(0,.25,(n,6)), -.92,.92)
    side = rng.integers(3,size=n)
    weights = np.array([[1,.48,.18],[.62,1,.62],[.18,.48,1]])[side]
    weights = np.tile(weights,(1,2))[:,None,:] * rng.uniform(.82,1.16,(n,1,6))
    onset = rng.uniform(2.6,5.5,(n,1,1)) + rng.normal(0,.27,(n,1,6))
    length = rng.uniform(duration-.8,duration+.8,(n,1,1))
    def pulse(t):
        return np.sin(np.pi*np.clip(t,0,1))
    c = -depth*rng.uniform(.54,.97,(n,1,1))*weights*pulse((w-onset)/length)
    c += weights*rng.uniform(.10,.53,(n,1,6))*pulse((w-onset-length)/3.5)
    c += rng.normal(0,.025,c.shape)
    # Opposing lateral modulations of sensorimotor activity.
    lateral = rng.normal(0,.032,(n,16,2))
    c[:,:,::3] += lateral
    c[:,:,2::3] -= lateral
    c[:,[0,1,2,14,15]]=0
    amp = np.exp(s[:,None]+np.exp(.5*s[:,None])*c)*[8,8,8,5,5,5]
    # Random quadratures normalized separately for each physical source and band.
    src = np.zeros((n,16,5,200))
    for b,f in enumerate([8,18]):
        art = rng.lognormal(0,.43,(n,16,2))*[[eye,.5*muscle],[.5*eye,muscle]][b]
        art *= 1+1.4*(rng.random(art.shape)<.18)
        rms = np.concatenate([amp[:,:,3*b:3*b+3],art],2)
        coeff = rng.normal(size=(n,16,5,10))
        coeff *= (rms/np.linalg.norm(coeff,axis=-1))[...,None]
        phase = 2*np.pi*np.arange(f,f+5)[:,None]*np.arange(200)/200
        src += coeff @ (np.sqrt(2)*np.vstack([np.sin(phase),np.cos(phase)]))
    # Smooth gain in log space. Include fractional cycles, monotonic creep,
    # exponential contact settling, and the former periodic case.
    t = w/15
    phase = rng.uniform(-np.pi,np.pi,(n,1,16))
    cycle = np.cos(2*np.pi*w/16+phase)
    creep = (2*t-1)*rng.normal(size=phase.shape)
    settling = (np.exp(-3*t)-.32)*rng.normal(size=phase.shape)
    wave = np.cos(np.pi*1.57*t+phase)
    path = [cycle,creep+.55*wave,settling+wave,.6*creep+.8*cycle][i%4]
    logg = rng.normal(0,spread,phase.shape) + drift*path
    gain = np.exp(logg-logg.mean(2,keepdims=True))
    eeg = (maps[:,None] @ src)*gain[...,None]
    eeg += rng.normal(0,sd,eeg.shape)
    # Electrode seating and release affect both ends of a session.
    bad = rng.random(gain.shape)<(loss + (.215 if i in (6,11) else .105)*((w<3)|(w>=14)))
    bad[:,1:] |= bad[:,:-1] & (rng.random(bad[:,1:].shape)<.25)
    bad &= bad.cumsum(2)<=6
    count = bad.sum()
    kind = rng.integers(3,size=(count,1))
    burst = rng.normal(0,28,(count,200))
    step = 85*(np.arange(200)>=rng.integers(20,180,(count,1)))
    eeg[bad] = (kind>0)*burst + (kind==2)*step
    arrays = [np.ascontiguousarray(v,dtype='f') for v in (eeg,maps,c,s)]
    return dict(cal=tuple(v[:k_cal] for v in arrays),
                **{'query_'+key:v[k_cal:] for key,v in zip(('eeg','maps','C','S'),arrays)})
