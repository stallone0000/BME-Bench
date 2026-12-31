    def restore(self, record):
        return infer(**record)

    def propagate(self, record, mean, state):
        return histories(mean, state)


import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded, solve_banded
from numba import njit


@njit
def posterior(cost, h, pi):
    n,c,s = cost.shape
    out = np.empty_like(cost)
    for j in range(c):
        f = pi.copy()
        b = np.ones(s)
        for i in range(n):
            z = 0.
            for l in range(s):
                f[l] = ((1-h)*f[l]+h*pi[l])*cost[i,j,l]
                z += f[l]
            for l in range(s):
                f[l] /= z
                out[i,j,l] = f[l]
        for i in range(n-1,-1,-1):
            z = 0.
            average = 0.
            for l in range(s):
                out[i,j,l] *= b[l]
                z += out[i,j,l]
                b[l] *= cost[i,j,l]
                average += b[l]*pi[l]
            for l in range(s):
                b[l] = h+(1-h)*b[l]/average
                out[i,j,l] /= z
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


def smooth(base, weights, target):
    n,d,_ = base.shape
    diag = weights
    rows = base.copy()
    for j in range(d):
        rows[:,j,:d-j] += diag[:,j:,j]
    factor = cholesky_banded(rows.reshape(n*d,-1).T,lower=True,check_finite=False)
    rhs = target.ravel()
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
    recon /= np.sqrt(1+np.sum(recon**2,axis=2,keepdims=True))
    base = recon[0]
    cost = []
    for lag in range(-2,3):
        score = (np.roll(base,-lag,axis=0)*recon).sum(2)
        score[:,[0,1,-2,-1]] = 0
        cost.append(score.reshape(4,-1,32).sum(2))
    lag = np.argmax(cost,axis=0).T-2
    lag[:,0] = 0
    return lag


def infer(y,lead,sd,ar,sigma,contact,montage):
    h,pi = contact[0],contact[1:]
    n = len(y)
    ok = np.isfinite(y)
    y = np.nan_to_num(y)
    shifts = align(y,lead[0])
    physical = prior(ar,sd)
    # Start with stronger separation of fast sources and ocular deflections.
    widened = np.convolve((sd[:,8] > 2*np.median(sd[:,8])).astype(float),
                          np.ones(53),mode="same") > 0
    initial_sd = sd.copy()
    initial_sd[widened,5:8] *= .23
    base = prior(ar,initial_sd)
    fields = lead.transpose(1,0,2).copy()
    avg = pi @ fields
    time = np.arange(n)[:,None]
    bank = np.arange(4)
    def indices(lag):
        return (time + lag.repeat(32,0)).clip(0,n-1)
    def gather(signal,lag):
        return signal.reshape(n,4,16,-1)[indices(lag),bank].reshape(n,64,-1)
    def solve(design, weights):
        outer = (design[...,None,:]*design[...,None]).reshape(4,-1,100)
        gram = weights.reshape(n,4,-1).transpose(1,0,2) @ outer
        rhs = (weights*y[...,None]).reshape(n,4,-1).transpose(1,0,2) @ design.reshape(4,-1,10)
        packed = np.concatenate([gram,rhs],axis=-1)
        out = np.zeros((n,110))
        for j,idx in enumerate(indices(shifts).T):
            np.add.at(out,idx,packed[j])
        return smooth(base,out[:,:100].reshape(n,10,10),out[:,100:])

    x,factor = solve(avg[:,None],ok[...,None]/sigma[0]**2)
    logscale = np.log(sigma)
    for it in range(10):
        pred = (x @ fields.reshape(-1,10).T).reshape(n,64,-1)
        err = (gather(pred,shifts)-y[...,None])/sigma
        cost = (.5*err**2+logscale)*ok[...,None]
        cost -= cost.min(axis=2,keepdims=True)
        likelihood = np.exp(-np.minimum(cost/(3 if it<2 else 1), (1.2 if it<5 else 60)))
        if it < 5:
            # Withhold contact evidence during ocular transients until neighboring assignments stabilize.
            likelihood[widened] = 1
        prob = posterior(likelihood,h,pi)
        if it in (0,2,5,8):
            weights = ok[...,None]*prob/sigma**2
            scores = []
            for lag in range(-2,3):
                residual = np.roll(pred,-lag,axis=0)-y[...,None]
                scores.append((weights*residual**2).reshape(-1,32,4,128).sum((1,3)))
            shifts = np.argmin(scores,axis=0)-2
            # Resolve consensus clock slips against the master bank.
            shifts = np.clip(shifts-shifts[:,:1],-2,2)
        if it == 6:
            base = physical
        # Reduce leverage of electrodes with uncertain spatial transfer.
        field_error = err*sigma
        diff = field_error-(prob*field_error).sum(2,keepdims=True)
        variance = (prob*diff**2).sum(2,keepdims=True)
        x,factor = solve(fields,ok[...,None]*prob/(sigma**2+variance))
    return x[:,:8],prob[:,:,0].copy(),factor
