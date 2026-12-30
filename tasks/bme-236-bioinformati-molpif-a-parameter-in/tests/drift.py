"""Simulated multiplexed reference measurements. The clean case stays with the grader."""
import numpy as np

def expose(rng, c, regime):
    n = len(c['obs'])
    # Independent calibration standards sampled at known instrument loads.
    loads = rng.uniform(-1., 1., (n, 9))
    loads[:, :8] = (np.arange(8) + rng.random((n,8))) / 4 - 1
    sd = rng.uniform(.14,.22,(n,8,1)) * np.r_[np.ones(3),np.full(13,3.5)]
    sd = sd * rng.uniform(.78,1.22,(n,8,16))
    missing = rng.random(sd.shape) < (.08,.14,.11,.18)[regime]
    # Common change boundaries, with unknown channel-specific thermal and load dependence.
    lengths = [n]
    if regime != 0:
        k = 3 if n>=9 and regime==3 else 2
        lengths = 3+rng.multinomial(n-3*k, np.full(k,1/k))
    signal = np.empty((n,9,16))
    i = 0
    for size in lengths:
        sl = slice(i,i+size)
        level, trend, sensitivity = rng.normal(size=(3,16))*np.r_[np.ones(3),np.full(13,3.5)]
        u = np.arange(size) - (size-1)/2
        signal[sl] = (.78*level + (.07,.06,.14,.09)[regime]*u[:,None,None]*trend
                      + (.48,.65,.56,.60)[regime]*loads[sl,:,None]*sensitivity)
        i += size
    bad = rng.random(sd.shape) < (.045,.03,.07,.045)[regime]
    bad |= rng.random((n,8,1)) < (.03,.04,.025,.05)[regime]
    raw = signal[:,:8] + sd*rng.normal(size=sd.shape)*np.where(bad,12,1)
    drift = signal[:,8]
    log_q = np.log(c['simplex']) + drift[:,3:]
    log_q -= np.max(log_q, axis=1, keepdims=True)
    log_q = np.maximum(log_q, -680.0)
    q = np.exp(log_q)
    return dict(c, obs=c['obs']+drift[:,:3], simplex=q/q.sum(1,keepdims=True),
                load=loads, standard=np.where(missing,0.,raw), noise=np.where(missing,0.,sd))
