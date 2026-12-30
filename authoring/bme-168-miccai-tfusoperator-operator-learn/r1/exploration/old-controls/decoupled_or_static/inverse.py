import numpy as np

def recover(c,K):
    # Fit a frequency-dependent bulk transmission from median pilot powers.
    # No relative phase correction.
    D=K[np.arange(3)[:,None],c['pv']]*c['pilot']
    base=np.median(abs(D.sum(-1)),1)
    ratio=np.median(c['coarse'],1)/base
    a=np.median(4e5/c['hz']*np.log(ratio))
    return np.zeros(16),np.full(16,a.clip(-.8,.55))
