
import numpy as np


def _tick(state, pools, pars, u, use, refill):
    x,y = pools
    e = state[0]
    released = x*(1-np.exp(-.0025*use*e))
    nxt = x-released+(1-x-y)*refill, np.exp(-2.5/12)*y+released
    return advance(state,pars,u-.12*e*(1-x)),nxt


def _condition(d, pars, record):
    # Leading dimension indexes simultaneous parameter perturbations.
    v = d['drive'].reshape(-1,*d['drive'].shape[-2:])
    initial = d['initial'].reshape(-1,v.shape[1],3)
    use = d['use'].ravel()
    refill = 1-np.exp(-2.5/d['recovery'].ravel())
    pools = (1.,0.)
    logs = []
    for j in range(v.shape[1]):
        e,i,w = initial[:,j].T
        if j:
            w = .18*w+.82*state[2]
        state = (e,i,w)
        for k,u in enumerate(v[:,j].T):
            state,pools = _tick(state,pools,pars,u,use,refill)
            if record and k%2:
                logs.append(np.stack(state[:2],-1))
    if record:
        return np.log1p(np.stack(logs,2))
    return state[2],pools


def identify(batch):
    # Static prior, with genuine conditioning and complete connected dynamics.
    theta = np.broadcast_to(batch['mean'][:,None],(*batch['start'].shape[:2],4)).copy()
    _condition(batch,theta.reshape(-1,4).T,False)
    return theta
