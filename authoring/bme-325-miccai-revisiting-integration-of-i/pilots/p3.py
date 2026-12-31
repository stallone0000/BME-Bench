"""Regional magnitude samples of a spoiled gradient echo liver dynamic study."""
import numpy as np

# Missing, copied, noise, vascular scaling, venous delay mix, spatial drift, ghost rate, timing SD
PROFILES = [
    (.56,.22,.080,1.,.05,.16,.08,.50),
    (.74,.18,.075,1.,.10,.18,.04,.51),
    (.50,.32,.090,.95,.18,.16,.08,.45),
    (.62,.24,.085,.71,.13,.14,.10,.55),
    (.58,.25,.115,1.,.06,.14,.10,.48),
    (.55,.24,.078,1.,.33,.16,.09,.58),
    (.57,.21,.090,.93,.08,.26,.08,.49),
    (.53,.23,.085,1.1,.08,.13,.22,.52),
    (.62,.26,.085,.93,.14,.17,.09,.84),
    (.67,.30,.105,.85,.19,.19,.12,.58),
    (.52,.25,.080,1.13,.03,.21,.15,.47),
    (.63,.20,.097,.88,.26,.20,.18,.66),
]


def sample(seed, profile, n, s):
    rng = np.random.default_rng(seed)
    normal, uniform = rng.normal, rng.random
    miss, swap, noise, scale, mix, drift, ghost, jitter = profile
    z = np.linspace(-1, 1, s)[None,:,None,None]
    phase = np.broadcast_to(np.arange(4), (n,s,4))
    # Muscle, aorta, portal vein, liver parenchyma, spleen
    base = np.array([1.05,1.48,1.48,.79,1.03])
    rho = np.array([1.,1.28,1.28,1.06,1.23])
    r0 = np.exp(normal(0,.10,(n,1,1,5))) / base
    bolus = np.array([[0,0,0,0,0],[.04,3.6,.52,.29,1.5],
                      [.12,1.48,2.35,.95,1.21],[.19,.86,1.04,.81,.77]])
    enhanced = bolus[None,None] * np.exp(normal(0,.16,(n,1,4,5)))
    enhanced[:,:,1] += mix*(enhanced[:,:,2]-enhanced[:,:,1])
    rate = r0 + scale * np.exp(normal(0,.17,(n,1,1,1))) * enhanced
    flip = np.deg2rad(rng.uniform(10,16,(n,1,1,1)))
    e = np.exp(-.004 * rate)
    sig = rho * np.sin(flip)*(1-e)/(1-np.cos(flip)*e)
    # Smooth phase-specific receiver profile and common anatomy across stations
    curve = np.sin(z*rng.uniform(1.5,4.5,(n,1,4,1))+rng.uniform(-3,3,(n,1,4,1)))
    gain = 6 + normal(0,.23,(n,1,1,1)) + normal(0,.16,(n,1,4,1)) + drift*curve
    anatomy = normal(0,.12,(n,1,1,5)) + normal(0,.13,(n,1,1,5))*z
    anatomy += normal(0,.055,(n,s,1,5))
    # Local partial volume, respiration, vessel-edge signal loss
    local = normal(0,noise*1.64,(n,s,4,5))
    local[...,0] *= .51
    # Partial-volume mixing of vascular ROIs towards parenchymal signal
    volume = rng.uniform(.10,.50,(n,1,1,2))
    sig[...,1:3] += volume*(sig[...,3:4] - sig[...,1:3])
    local += (uniform((n,s,4,5)) < ghost)*normal(-.11,.27,(n,s,4,5))
    mag = np.exp(gain + anatomy + local)*sig/sig[...,0:1]
    # Station-dependent complex noise plus occasional through-ROI ghost streaks
    sigma = mag[...,0:1,None,None]*noise*.6
    shape = (n,s,4,5,5,5)
    real = mag[...,None,None] + sigma*normal(size=shape)
    real += (uniform(shape[:-1]+(1,))<ghost*.32)*sigma*normal(0,7,shape[:-1]+(1,))
    pixels = np.rint(np.hypot(real,sigma*normal(size=shape))).clip(0,65535).astype('f')
    # Header block can belong to a different dynamic. Shared slice omissions.
    bad = uniform(phase.shape) < swap
    donor = (phase + bad*rng.integers(1,4,phase.shape))%4
    # Repeated header block errors persist along a slab.
    for j in range(1,s):
        keep = uniform((n,4)) < .86
        donor[:,j] = np.where(keep,donor[:,j-1],donor[:,j])
    bad = donor != phase
    tags = donor[...,None] + normal(size=(*phase.shape,3))*[jitter,.25,.68]
    tags[...,0] += normal(0,.17,(n,1,1))
    tags[...,1] = np.rint(tags[...,1])
    tags[uniform(tags.shape) < miss] = np.nan
    tags[uniform((n,s))<.09] = np.nan
    tags = tags.astype('f')
    ix = uniform(phase.shape).argsort(-1)
    rows = np.arange(n)[:,None,None], np.arange(s)[None,:,None], ix
    return pixels[rows], tags[rows], bad[rows], ix.argsort(-1)
