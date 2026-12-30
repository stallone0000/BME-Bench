import numpy as np

AXES = ['Inheritance','Crossover','Event','False discovery','Miss','Rate']
POOL = [0.00167, 0.00311, 0.102, 0.155, 0.425, 0.00540]
LOCAL = [0.00290, 0.00515, 0.140, 0.248, 0.655, 0.00770]

def tally(p,truth,out):
    origin,change,label = truth
    o,c,v = out
    valid = p.valid
    winner = 1+v[:,:,1:].argmax(-1)
    called = valid & (v[:,:,1:].max(-1)>=.5)
    hits = (called & (winner==label)).sum()
    events = valid & (label!=0)
    rate = 0.
    for g in range(3):
        mask = valid & (np.digitize(p.unit,[3,7])==g)[:,None]
        rate += abs((1-v[:,:,0][mask]).sum()-events[mask].sum())
    return np.array([
        [np.square(o-origin).sum(),o.size],
        [np.square(c[1:]-change[1:]).sum(),c[1:].size],
        [np.square(v[valid]-np.eye(13)[label[valid]]).sum(),valid.sum()],
        [called.sum()-hits,called.sum()],
        [events.sum()-hits,events.sum()],
        [rate,2*valid.sum()]])
