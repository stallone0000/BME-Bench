"""Synthetic, independent microelectrode array recordings."""
import numpy as np
from scipy.special import expit

# side, action, interaction, fold drift, cue error, latency SD,
# block wander, shared noise, channel mask, burst rate, tonic fraction
REGIMES = [
    (6, 6, 3, .24,.24,4, 5,2,.06,.08,.65),
    (2, 6, 5, .29,.28,5, 6,2,.05,.06,.58),
    (4, 4, 6, .26,.22,5, 5,2,.07,.10,.62),
    (5, 5, 4, .48,.23,3, 7,2,.04,.06,.72),
    (3, 6, 4, .22,.35,4, 4,2,.04,.08,.53),
    (4, 5, 4, .25,.25,7, 5,2,.05,.09,.62),
    (5, 6, 4, .28,.25,4,10,2,.06,.12,.55),
    (5, 6, 4, .21,.22,4, 6,4,.03,.08,.65),
    (5, 6, 5, .22,.25,4, 5,2,.18,.05,.68),
    (4, 5, 5, .21,.23,5, 5,2,.04,.43,.61),
    (4, 6, 5, .26,.25,5, 4,2,.05,.07,.23),
    (3, 5, 5, .33,.30,6, 7,3,.10,.21,.55),
]


def sample(regime, seed):
    rng = np.random.default_rng(seed)
    side, act, inter, drift, err, jitter, wander, shared, loss, burst, tonic = REGIMES[regime]
    n, c = 256, 64
    b = np.repeat(np.arange(8), 32)
    f = b // 4
    cue = np.concatenate([rng.permutation(np.tile(np.arange(16), 2)) for _ in range(8)])
    wrong = rng.random(n) < err * (.7 + .6*b/7)
    alt = np.where(rng.random(n)<.45, cue ^ 8,
                   (cue//8)*8 + (cue + rng.integers(1,8,n))%8)
    y = np.where(wrong, alt, cue)
    t0 = rng.uniform(14,21) + rng.uniform(-3,4)*b/7
    lag = np.clip(np.rint(t0 + jitter*rng.normal(size=n)), 8,30).astype(int)
    time = np.arange(-12,75)[None,:] - lag[:,None]
    # Two broad recruitment modes shared by both acquisition halves.
    width = rng.uniform(1.0,2.1)
    peak = rng.uniform(6,12)
    duration = rng.uniform(7,12)
    late = rng.uniform(20,30)
    def envelope(t):
        onset = expit(t/width)
        a = onset*(tonic+(1-tonic)*np.exp(-.5*((t-peak)/duration)**2))
        z = onset*np.exp(-.5*((t-late)/rng_width)**2)
        return np.stack([a,z],axis=-1)
    rng_width = rng.uniform(6,10)
    def field():
        s = rng.normal(size=(1,1,2,c))
        m, i = rng.normal(size=(2,1,8,2,c))
        sign = np.array([1.,-1.])[:,None,None,None]
        return (side*s*sign + act*(m-m.mean(1,keepdims=True))
                + inter*sign*(i-i.mean(1,keepdims=True)))
    weights = field()[None] + drift*np.stack([field(),field()])
    weights *= np.array([1,.67])[None,None,None,:,None]
    weights = 23*np.tanh(weights/23)
    truth = np.einsum('fsmkc,tk->fsmtc',weights,envelope(np.arange(40)))
    truth -= truth.mean((1,2),keepdims=True)
    # Delay-to-go population recruitment and trial-specific state fluctuations.
    common = rng.uniform(3,7) + rng.normal(size=c)*7
    motor = envelope(time) @ weights.reshape(2,16,2,c)[f,y]
    motor += expit(time/width)[:,:,None]*common
    spread = .28 if regime==11 else .23
    motor *= rng.lognormal(-.5*spread**2,spread,(n,1,1))
    level = rng.uniform(31,54,c) + np.clip(rng.normal(size=(8,c))*wander,-15,20)
    level = np.maximum(level,26)
    noise = rng.normal(size=(n,4)) @ rng.normal(size=(4,c)) * (shared+4)/2
    rate = level[b,None,:] + noise[:,None,:] + motor
    tx = rng.poisson(np.maximum(rate,1)*.02).astype(np.int16)
    for i in np.flatnonzero(rng.random(n)<burst):
        start = rng.integers(10,78)
        length = rng.integers(1,5)
        bank = rng.integers(0,4)*16
        tx[i,start:start+length,bank:bank+16] += rng.poisson(6,(length,16))
    missing = rng.random((8,c)) < loss*.7
    missing[np.arange(8),:] &= (np.arange(c)[None,:]%4 != b[::32,None]%4)
    mask = missing[b] | (rng.random((n,c)) < loss*.5)
    tx = np.where(mask[:,None,:],np.int16(-1),tx)
    return (tx,b,cue),(y,lag,truth)
