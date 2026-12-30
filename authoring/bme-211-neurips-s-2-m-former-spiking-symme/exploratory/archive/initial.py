    def restore(self, record):
        return infer(**record)

    def propagate(self, record, mean, state):
        return histories(mean, state)


import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded, solve_banded
from numba import njit


@njit
def contact_odds(delta, enter, leave):
    # Forward and backward messages excluding the local emission.
    nt,nc = delta.shape
    odds = np.exp(np.clip(delta,-45.,45.))
    out = np.empty_like(delta)
    for j in range(nc):
        f = enter/leave
        for i in range(nt):
            f *= odds[i,j]
            out[i,j] = f
            f = (enter + (1-leave)*f) / (1-enter + leave*f)
        b = 1.
        for i in range(nt-1,-1,-1):
            post = out[i,j]*b
            out[i,j] = post/(1+post)
            b *= odds[i,j]
            b = (leave + (1-leave)*b) / (1-enter + enter*b)
    return out


def prior(ar, sd):
    n,d = sd.shape
    rows = np.zeros((n,d,2*d+1))
    prec = sd**-2
    terms = [np.ones(d),-ar[:,0],-ar[:,1]]
    for j in range(3):
        for i in range(j+1):
            rows[:n-j,:,(j-i)*d] += terms[i]*terms[j]*prec[j:]
    return rows


def smooth(base, lead, weights, target):
    n,d,_ = base.shape
    diag = (weights[:,None,:]*lead.T) @ lead
    rows = base.copy()
    for j in range(d):
        rows[:,j,:d-j] += diag[:,j:,j]
    factor = cholesky_banded(rows.reshape(n*d,-1).T,lower=True,check_finite=False)
    rhs = (target @ lead).ravel()
    x = cho_solve_banded((factor,True),rhs,check_finite=False)
    return x.reshape(n,d),factor


def histories(mean, factor):
    # Draw with the inverse transpose of the information square root.
    k = len(factor)-1
    upper = np.zeros_like(factor)
    for j in range(k+1):
        upper[k-j,j:] = factor[j,:factor.shape[1]-j]
    eps = np.random.default_rng(163).normal(size=(factor.shape[1],4))
    z = solve_banded((0,k),upper,eps,check_finite=False)
    z = z.T.reshape(4,len(mean),10)[:,:,:8]
    return mean+np.concatenate((z,-z))


def align(y, lead):
    # Compare overlapping samples after projecting into the common source basis.
    n = len(y)
    q = y.reshape(n,4,16).transpose(1,0,2)
    fields = lead.reshape(4,16,10)
    recon = q @ np.linalg.solve(fields.transpose(0,2,1)@fields + 2*np.eye(10),
                                fields.transpose(0,2,1)).transpose(0,2,1)
    base = recon[0]
    cost = []
    for lag in [-2,0,2]:
        score = (np.roll(base,-lag,axis=0)*recon).sum(2)
        score[:,[0,1,-2,-1]] = 0
        cost.append(score.reshape(4,-1,32).sum(2))
    lag = np.argmax(cost,axis=0).T*2-2
    lag[:,0] = 0
    return lag


def infer(y,lead,sd,ar,sigma,contact,montage):
    enter,leave,g,k = contact
    n = len(y)
    ok = np.isfinite(y)
    y = np.nan_to_num(y)
    shifts = align(y,lead)
    base = prior(ar,sd)
    prob = np.full_like(y,enter/(enter+leave))
    # Start with moment-matched gain.
    first = 1-prob+g*prob
    time = np.arange(n)[:,None]
    bank = np.arange(4)
    def indices(lag):
        return (time + lag.repeat(32,0)).clip(0,n-1)
    def gather(signal,lag):
        return signal.reshape(n,4,16)[indices(lag),bank].reshape(n,64)
    def scatter(values,lag):
        out = np.zeros((n,4,16))
        np.add.at(out,(indices(lag),bank),values.reshape(n,4,16))
        return out.reshape(n,64)

    for it in range(9):
        w = (1-prob+prob*(g/k)**2)
        v = (1-prob+prob*g/k**2)
        if it==0:
            w,v = first**2,first
        a = scatter(ok*w,shifts)/sigma**2
        b = scatter(ok*y*v,shifts)/sigma**2
        x,factor = smooth(base,lead,a,b)
        if it==8:
            break
        model = x @ lead.T
        def emissions(pred):
            clean = .5*((y-pred)/sigma)**2
            noisy = .5*((y-g*pred)/(sigma*k))**2+np.log(k)
            return clean*ok,noisy*ok

        if it in (1,3,5):
            costs = []
            for lag in [-2,0,2]:
                c,d = emissions(np.roll(model,-lag,axis=0))
                score = np.minimum(c,d) if it==1 else c*(1-prob)+d*prob
                costs.append(score.reshape(-1,32,4,16).sum((1,3)))
            shifts = 2*np.argmin(costs,axis=0)-2
            shifts[:,0] = 0
        clean,noisy = emissions(gather(model,shifts))
        delta = (clean-noisy) / (2. if it==0 else 1.)
        prob = contact_odds(delta,enter,leave)
    return x[:,:8],factor
